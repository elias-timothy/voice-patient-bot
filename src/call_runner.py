import asyncio
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from livekit import api

load_dotenv(".env.local")


async def make_call() -> None:
    trunk_id = os.environ["SIP_OUTBOUND_TRUNK_ID"]
    caller_number = os.environ["CALLER_PHONE_NUMBER"]
    target_number = os.environ["TARGET_PHONE_NUMBER"]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    room_name = f"patient-call-{stamp}"

    lkapi = api.LiveKitAPI()
    try:
        dispatch = await lkapi.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name="voice-patient-bot",
                room=room_name,
            )
        )
        print(f"Dispatched agent to room={room_name} (dispatch_id={dispatch.id})")

        sip_participant = await lkapi.sip.create_sip_participant(
            api.CreateSIPParticipantRequest(
                sip_trunk_id=trunk_id,
                sip_call_to=target_number,
                sip_number=caller_number,
                room_name=room_name,
                participant_identity="clinic-line",
                participant_name="Medical Clinic Line",
                wait_until_answered=True,
            )
        )
        print(
            f"Call answered! participant_id={sip_participant.participant_id}, "
            f"sip_call_id={sip_participant.sip_call_id}"
        )
    finally:
        await lkapi.aclose()


if __name__ == "__main__":
    asyncio.run(make_call())
