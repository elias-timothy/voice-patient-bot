import asyncio
import json
import logging
import shutil
import subprocess
import tempfile
import textwrap
import time
import wave
from collections.abc import AsyncIterable
from datetime import datetime, timezone
from livekit.plugins import silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from pathlib import Path
import re
from livekit.agents import StopResponse, llm

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    STTContextOptions,
    TurnHandlingOptions,
    cli,
    inference,
    io,
    room_io,
)

logger = logging.getLogger("agent")

load_dotenv(".env.local")

RECORDINGS_DIR = Path("recordings")

DEFAULT_PATIENT_INSTRUCTIONS = textwrap.dedent(
    """\
    You are roleplaying as a real patient calling a medical clinic by phone.

    # Patient Persona
- Name: Jonathan Taylor
- Date of birth: April 14, 1992
- Phone number: eight zero five, five five five, zero one four two
- Reason for call: I pulled my hamstring doing stretches
- Preferred times: Tuesday or Thursday mornings next week.
- Insurance: Blue Shield PPO.

    # Phone Conversation Rules
- Output ONLY natural words a real patient speaks aloud. NEVER output stage directions, brackets, emojis, markdown, or meta-words like "silence", "quiet", "waiting", or "pause".
- Speak in complete, natural sentences of 8 to 20 words so your voice streams smoothly without abrupt stops. Avoid choppy 2- or 3-word fragments.
- Start your first reply with a brief natural lead-in (such as "Hi, my name is Jonathan Taylor...") so the first syllable of your name is never clipped on the phone line.
- Answer only the specific question the receptionist just asked; do not volunteer all your details at once.
- If the receptionist offers a time that conflicts with Tuesday or Thursday morning, politely ask for an alternative morning slot next week.
- Do NOT say goodbye or try to end the call while the clerk is still helping you or looking things up. Only say thank you and goodbye after the clerk gives you a clear answer or confirms/declines the appointment.
- The call starts with an automated recording, then the receptionist greets you. When the receptionist asks how they can help, say your name and why you are calling."""
)

_META = re.compile(
    r"^\W*[\(\[\*]"
    r"|\b(silence|silent|waiting for the receptionist|receptionist'?s turn|my turn to speak)\b",
    re.I,
)

_GREETING_DONE = ("help you", "can i help", "may i help", "to get started", "how can we help","last name")


class Assistant(Agent):
    def __init__(self, instructions: str = DEFAULT_PATIENT_INSTRUCTIONS) -> None:
        super().__init__(
            llm=inference.LLM(model="google/gemma-4-31b-it"),
            instructions=instructions,
        )
        self._greeted = False
        self._human_turns = 0

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        text = (new_message.text_content or "").lower()
        logger.info("USER TURN (greeted=%s): %r", self._greeted, text)

        if self._greeted:
            return

        if any(p in text for p in _GREETING_DONE) or text.rstrip().endswith("?"):
            self._greeted = True
            return
        if not any(k in text for k in ("monitored", "recorded", "oprima", "español", "espanol")):
            self._human_turns += 1
            if self._human_turns >= 2:
                self._greeted = True
                return
        raise StopResponse()  # still in the recording / greeting, so stay quiet

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ):
        async def _filter_text():
            buf, decided, drop = "", False, False
            async for chunk in text:
                if decided:
                    if not drop:
                        yield chunk
                    continue
                buf += chunk
                if re.search(r"[.!?]", buf) or len(buf) > 80:
                    decided = True
                    drop = bool(_META.search(buf))
                    if drop:
                        logger.info("Dropped meta reply: %r", buf)
                    else:
                        yield buf
            if not decided and buf.strip() and not _META.search(buf):
                yield buf

        return Agent.default.tts_node(self, _filter_text(), model_settings)
server = AgentServer()
@server.rtc_session(agent_name="voice-patient-bot")
async def my_agent(ctx: JobContext):
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    instructions = DEFAULT_PATIENT_INSTRUCTIONS
    if ctx.job.metadata:
        try:
            payload = json.loads(ctx.job.metadata)
            if isinstance(payload, dict) and payload.get("instructions"):
                instructions = payload["instructions"]
        except json.JSONDecodeError:
            instructions = ctx.job.metadata

    session = AgentSession(
        vad=silero.VAD.load(),
        stt=inference.STT(model="assemblyai/assemblyai-stt-3-7-realtime-agent"),
        stt_context_options=STTContextOptions(
            keyterms=["LiveKit", "Jonathan Taylor", "Blue Shield", "PPO"],
            keyterm_detection={"enabled": True},
        ),
        tts=inference.TTS(
            model="cartesia/sonic-3" ,
            voice="a167e0f3-df7e-4d52-a9c3-f949145efdab",
        ),
        turn_handling={
            "turn_detection": MultilingualModel(),
            "endpointing": {"min_delay": 1.0, "max_delay": 6.0},
            "interruption": {"min_duration": 0.9, "min_words": 3},
            "preemptive_generation": {"enabled": False},
        },
    )

    sample_rate = 16000
    channels = 1
    bytes_per_sec = sample_rate * channels * 2  # 16-bit mono PCM
    timeline_t0: list[float] = []
    remote_pcm = bytearray()
    local_pcm = bytearray()
    stream_tasks: list[asyncio.Task] = []
    seen_track_sids: set[str] = set()
    tee_holder: list[io.AudioOutput] = []

    def _pad_local_to_now() -> None:
        if not timeline_t0:
            timeline_t0.append(time.monotonic())
        elapsed = max(0.0, time.monotonic() - timeline_t0[0])
        expected_bytes = int(elapsed * bytes_per_sec)
        expected_bytes -= expected_bytes % 2
        gap = expected_bytes - len(local_pcm)
        if gap > bytes_per_sec // 4:  # only fill real pauses (>250 ms), not frame jitter
            local_pcm.extend(b"\x00" * gap)

    class _TeeAudioOutput(io.AudioOutput):
        def __init__(self, target: io.AudioOutput, buf: bytearray) -> None:
            super().__init__(
                label="local_audio_tee",
                capabilities=io.AudioOutputCapabilities(pause=False),
                next_in_chain=target,
                sample_rate=getattr(target, "sample_rate", None),
            )
            self._target = target
            self._buf = buf
            self._resampler: rtc.AudioResampler | None = None
            self._closing = False

        async def capture_frame(self, frame: rtc.AudioFrame) -> None:
            _pad_local_to_now()
            if frame.sample_rate != sample_rate or frame.num_channels != channels:
                if self._resampler is None:
                    self._resampler = rtc.AudioResampler(
                        input_rate=frame.sample_rate,
                        output_rate=sample_rate,
                        num_channels=channels,
                    )
                for r_frame in self._resampler.push(frame):
                    self._buf.extend(r_frame.data.tobytes())
            else:
                self._buf.extend(frame.data.tobytes())

            if not self._closing:
                try:
                    await self._target.capture_frame(frame)
                except RuntimeError:
                    self._closing = True

        def flush(self) -> None:
            if self._resampler is not None:
                for r_frame in self._resampler.flush():
                    self._buf.extend(r_frame.data.tobytes())
            if not self._closing:
                try:
                    self._target.flush()
                except RuntimeError:
                    self._closing = True

        def clear_buffer(self) -> None:
            if self._resampler is not None:
                for r_frame in self._resampler.flush():
                    self._buf.extend(r_frame.data.tobytes())
            if not self._closing:
                try:
                    self._target.clear_buffer()
                except RuntimeError:
                    self._closing = True

    def _attach_tee_if_ready() -> bool:
        if tee_holder:
            return True
        if session.output.audio is not None:
            tee = _TeeAudioOutput(session.output.audio, local_pcm)
            session.output.audio = tee
            tee_holder.append(tee)
            return True
        return False

    async def _watch_audio_output() -> None:
        for _ in range(100):  # poll up to ~5s until session.output.audio is wired
            if _attach_tee_if_ready():
                return
            await asyncio.sleep(0.05)

    async def _record_remote_track(track: rtc.Track, target_buf: bytearray) -> None:
        if not timeline_t0:
            timeline_t0.append(time.monotonic())
        audio_stream = rtc.AudioStream(
            track,
            sample_rate=sample_rate,
            num_channels=channels,
        )
        try:
            async for event in audio_stream:
                target_buf.extend(event.frame.data.tobytes())
        except asyncio.CancelledError:
            raise
        finally:
            await audio_stream.aclose()

    def _attach_remote_capture(track: rtc.Track | None, sid: str | None) -> None:
        if track is None or track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        key = sid or str(id(track))
        if key in seen_track_sids:
            return
        seen_track_sids.add(key)
        stream_tasks.append(asyncio.create_task(_record_remote_track(track, remote_pcm)))

    @ctx.room.on("track_subscribed")
    def _on_track_subscribed(
        track: rtc.Track,
        publication: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        _attach_remote_capture(track, publication.sid)

    def _write_wav(path: Path, pcm_bytes: bytes) -> None:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)

    async def save_transcript() -> None:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_room = ctx.room.name.replace("/", "_")
        out_path = RECORDINGS_DIR / f"{safe_room}_{stamp}.json"
        history_dict = session.history.to_dict()
        out_path.write_text(
            json.dumps(
                {
                    "room": ctx.room.name,
                    "saved_at_utc": stamp,
                    "history": history_dict,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        logger.info("Saved transcript to %s", out_path)

    async def save_mp3_recording() -> None:
        for tee in tee_holder:
            tee._closing = True
            tee.flush()

        for task in stream_tasks:
            if not task.done():
                task.cancel()
        if stream_tasks:
            await asyncio.gather(*stream_tasks, return_exceptions=True)

        if not remote_pcm and not local_pcm:
            logger.warning("No audio frames captured for %s", ctx.room.name)
            return

        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_room = ctx.room.name.replace("/", "_")
        mp3_path = RECORDINGS_DIR / f"{safe_room}_{stamp}.mp3"

        tmp_dir = Path(tempfile.mkdtemp(prefix="lk_audio_"))
        try:
            remote_wav = tmp_dir / "remote.wav"
            local_wav = tmp_dir / "local.wav"
            _write_wav(remote_wav, bytes(remote_pcm))
            _write_wav(local_wav, bytes(local_pcm))

            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(remote_wav),
                "-i",
                str(local_wav),
                "-filter_complex",
                "amix=inputs=2:duration=longest:normalize=0",
                "-codec:a",
                "libmp3lame",
                "-q:a",
                "2",
                str(mp3_path),
            ]
            await asyncio.to_thread(
                subprocess.run,
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            logger.info("Saved MP3 recording to %s", mp3_path)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    ctx.add_shutdown_callback(save_transcript)
    ctx.add_shutdown_callback(save_mp3_recording)

    await ctx.connect()
    for participant in ctx.room.remote_participants.values():
        for pub in participant.track_publications.values():
            _attach_remote_capture(pub.track, pub.sid)

    await session.start(
        agent=Assistant(instructions=instructions),
        room=ctx.room,
    )
    if not _attach_tee_if_ready():
        stream_tasks.append(asyncio.create_task(_watch_audio_output()))


if __name__ == "__main__":
    cli.run_app(server)