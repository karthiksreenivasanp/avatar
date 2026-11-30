"""Test live WebRTC session with Sarvam engine on local streamer."""

import asyncio
import os
import json
import time
import httpx
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack

async def test_live():
    pc = RTCPeerConnection()
    audio_frames_received = 0
    video_frames_received = 0
    start_time = time.time()

    @pc.on("track")
    def on_track(track: MediaStreamTrack):
        print(f"[Client] Inbound track received: kind={track.kind}")
        async def drain():
            nonlocal audio_frames_received, video_frames_received
            while True:
                try:
                    frame = await track.recv()
                    if track.kind == "audio":
                        audio_frames_received += 1
                        if audio_frames_received <= 5 or audio_frames_received % 50 == 0:
                            print(f"[Audio] frame #{audio_frames_received} rate={frame.sample_rate}")
                    elif track.kind == "video":
                        video_frames_received += 1
                        if video_frames_received <= 5 or video_frames_received % 25 == 0:
                            print(f"[Video] frame #{video_frames_received} time={time.time()-start_time:.2f}s")
                except Exception as e:
                    break
        asyncio.create_task(drain())

    pc.addTransceiver("video", direction="recvonly")
    pc.addTransceiver("audio", direction="recvonly")

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    print("[Client] Sending offer with Malayalam Sarvam Engine to http://127.0.0.1:7860/offer ...")
    payload = {
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type,
        "avatar_id": "maria",
        "background_id": "aloe_window",
        "engine": {
            "type": "sarvam",
            "api_key": os.environ.get("SARVAM_API_KEY", ""),
            "speaker": "kavya",
            "language_code": "ml-IN",
            "prompt": "",
        }
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post("http://127.0.0.1:7860/offer", json=payload)
        resp.raise_for_status()
        answer_data = resp.json()

    print("[Client] Received answer, setting remote description...")
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer_data["sdp"], type=answer_data["type"]))

    print("[Client] Waiting 3 seconds for initial greeting...")
    await asyncio.sleep(3.0)

    async with httpx.AsyncClient(timeout=5.0) as client:
        state = (await client.get("http://127.0.0.1:7860/session-state")).json()
        print("[Client] Initial session state:", state)

    # Now test /chat endpoint with Malayalam prompt
    print("[Client] Calling POST /chat with Malayalam: 'സുഖമാണോ?' ...")
    async with httpx.AsyncClient(timeout=10.0) as client:
        chat_resp = await client.post("http://127.0.0.1:7860/chat", json={"text": "സുഖമാണോ?"})
        print("[Client] /chat response:", chat_resp.json())

    # Monitor session state as LLM reasons and speaks
    for i in range(8):
        await asyncio.sleep(1.0)
        async with httpx.AsyncClient(timeout=5.0) as client:
            st = (await client.get("http://127.0.0.1:7860/session-state")).json()
            print(f"[Client] T+{i+1}s: status={st.get('status')} speaking={st.get('is_speaking')} reply='{st.get('assistant_reply')}'")

    print(f"[Client] Total frames: Audio={audio_frames_received}, Video={video_frames_received}")
    await pc.close()
    print("[Client] Test completed successfully!")

if __name__ == "__main__":
    asyncio.run(test_live())
