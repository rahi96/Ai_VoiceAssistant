"""Local terminal tester for the OpenAI Realtime API voice path.

This is the SUB-SECOND path. Unlike tests/local_voice_conversation.py (which
runs the slow sequential STT -> LLM -> TTS HTTP pipeline), this script opens a
single streaming WebSocket to the OpenAI Realtime API:

  microphone --> Realtime API --> speaker

Server-side VAD decides when you've stopped talking, the model streams audio
back immediately, and barge-in works (start talking to interrupt the agent).

It prints the REAL response latency per turn: the time from when the server
detects you stopped speaking to the first audio byte coming back.

Run:
    python tests/realtime_voice_local.py
    python tests/realtime_voice_local.py --voice marin --model gpt-realtime-2025-08-28

Press Ctrl+C to stop. An average latency summary is printed on exit.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001
    print("Missing audio dependency. Install with:")
    print("    python -m pip install sounddevice numpy")
    raise

from src.core.services.openai_realtime import RealtimeSession

# OpenAI Realtime PCM audio: 16-bit signed, mono, 24 kHz, little-endian.
SAMPLE_RATE = 24000
BLOCK = 480  # 20 ms per block at 24 kHz

SYSTEM_PROMPT = (
    "You are a warm, professional AI phone receptionist for Bahrain HomeCare Group. "
    "You help callers book home services: AC repair, home deep cleaning, at-home salon, "
    "and general maintenance. Keep every reply short and natural — one sentence, and ask "
    "at most one question at a time. Sound human and efficient, not robotic."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local OpenAI Realtime API voice tester.")
    parser.add_argument("--model", default=os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime-2025-08-28"))
    parser.add_argument("--voice", default=os.getenv("OPENAI_REALTIME_VOICE", "alloy"))
    parser.add_argument(
        "--full-duplex",
        action="store_true",
        help="Disable mic gating (use ONLY with a headset). Enables barge-in but causes "
        "an echo self-talk loop on open speakers.",
    )
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("OPENAI_API_KEY is missing in .env")
        return 1

    print(f"Model: {args.model}   Voice: {args.voice}")
    print("Connecting to OpenAI Realtime API...")

    session = RealtimeSession(
        api_key=api_key,
        model=args.model,
        system_prompt=SYSTEM_PROMPT,
        voice=args.voice,
        audio_format="audio/pcm",
        sample_rate=SAMPLE_RATE,
        enable_input_transcription=True,
    )
    await session.connect()

    # Thread-safe bridges between the PortAudio callback threads and asyncio.
    mic_q: "queue.Queue[bytes]" = queue.Queue()
    play_buf = bytearray()
    play_lock = threading.Lock()
    stop = asyncio.Event()
    state = {"awaiting": False, "t_stop": 0.0, "latencies": [], "agent_audio_until": 0.0}
    half_duplex = not args.full_duplex

    def mic_cb(indata, frames, time_info, status):  # noqa: ANN001
        mic_q.put(bytes(indata))

    def spk_cb(outdata, frames, time_info, status):  # noqa: ANN001
        nbytes = frames * 2  # int16 mono
        with play_lock:
            take = min(nbytes, len(play_buf))
            chunk = bytes(play_buf[:take])
            del play_buf[:take]
        if len(chunk) < nbytes:
            chunk += b"\x00" * (nbytes - len(chunk))
        outdata[:] = chunk

    in_stream = sd.RawInputStream(
        samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16", channels=1, callback=mic_cb
    )
    out_stream = sd.RawOutputStream(
        samplerate=SAMPLE_RATE, blocksize=BLOCK, dtype="int16", channels=1, callback=spk_cb
    )
    in_stream.start()
    out_stream.start()

    async def sender() -> None:
        """Forward microphone audio to the Realtime API continuously.

        In half-duplex mode (default), mic frames are dropped while the agent is
        speaking so the model never hears its own voice echoing back through the
        speakers (which otherwise triggers an endless self-talk loop).
        """
        while not stop.is_set():
            try:
                chunk = mic_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.005)
                continue
            if half_duplex and time.perf_counter() < state["agent_audio_until"]:
                continue  # agent is speaking — gate the mic to kill echo
            await session.send_audio(base64.b64encode(chunk).decode())

    async def receiver() -> None:
        async for ev in session.events():
            etype = ev.get("type", "")

            if etype == "session.updated":
                mode = "full-duplex (headset)" if args.full_duplex else "half-duplex (echo-safe)"
                print(f"\nConnected [{mode}]. Start talking — Ctrl+C to stop.\n" + "-" * 50)

            elif etype == "input_audio_buffer.speech_started":
                # Barge-in: dump any agent audio still queued for playback.
                with play_lock:
                    play_buf.clear()

            elif etype == "input_audio_buffer.speech_stopped":
                state["t_stop"] = time.perf_counter()
                state["awaiting"] = True

            elif etype.endswith("audio.delta") and ev.get("delta"):
                if state["awaiting"]:
                    ms = (time.perf_counter() - state["t_stop"]) * 1000.0
                    state["latencies"].append(ms)
                    print(f"  [response latency: {ms:.0f} ms]")
                    state["awaiting"] = False
                with play_lock:
                    play_buf.extend(base64.b64decode(ev["delta"]))
                    buffered_sec = len(play_buf) / 2 / SAMPLE_RATE
                # Keep the mic gated until this audio finishes playing (+ tail).
                state["agent_audio_until"] = time.perf_counter() + buffered_sec + 0.25

            elif etype == "conversation.item.input_audio_transcription.completed":
                text = (ev.get("transcript") or "").strip()
                if text:
                    print(f"you:   {text}")

            elif etype.endswith("audio_transcript.done"):
                text = (ev.get("transcript") or "").strip()
                if text:
                    print(f"agent: {text}")

            elif etype == "error":
                print(f"  ERROR: {ev.get('error', {}).get('message')}")

    send_task = asyncio.create_task(sender())
    recv_task = asyncio.create_task(receiver())

    try:
        await recv_task
    except asyncio.CancelledError:
        pass
    finally:
        stop.set()
        send_task.cancel()
        try:
            in_stream.stop()
            in_stream.close()
            out_stream.stop()
            out_stream.close()
        except Exception:  # noqa: BLE001
            pass
        await session.close()

        lat = state["latencies"]
        if lat:
            print("-" * 50)
            print(
                f"Turns: {len(lat)}   "
                f"avg: {sum(lat) / len(lat):.0f} ms   "
                f"min: {min(lat):.0f} ms   max: {max(lat):.0f} ms"
            )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nstopped")
