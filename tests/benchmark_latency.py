"""
Voice agent latency benchmark — measures real API call times.

Usage:
    python tests/benchmark_latency.py
    python tests/benchmark_latency.py --realtime      # also test OpenAI Realtime WebSocket
    python tests/benchmark_latency.py --live-server   # test against running server on :8000

Results are printed as a table with min/avg/max over multiple runs.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# Load .env before anything else
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(env_file)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
OPENAI_TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
OPENAI_TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "alloy")
OPENAI_REALTIME_MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview")

RUNS = 3  # repetitions per benchmark

SYSTEM_PROMPT = (
    "You are a friendly home-services booking assistant for Bahrain HomeCare Group. "
    "Keep all replies under 30 words."
)

SIMPLE_MESSAGES = [
    {"role": "user", "content": "What services do you offer?"},
]
BOOKING_MESSAGES = [
    {"role": "user", "content": "I want to book AC repair in Manama tomorrow at 6 PM."},
]


# ─────────────────────────────────────────────────────────────────────────────
# Timing helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _stats(samples: list[int]) -> str:
    if not samples:
        return "no data"
    return f"min={min(samples)}ms  avg={sum(samples)//len(samples)}ms  max={max(samples)}ms"


# ─────────────────────────────────────────────────────────────────────────────
# 1. LLM latency — simple reply (no tools)
# ─────────────────────────────────────────────────────────────────────────────

async def bench_llm_simple(client) -> list[int]:
    samples: list[int] = []
    for i in range(RUNS):
        t = time.perf_counter()
        await client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *SIMPLE_MESSAGES,
            ],
            max_tokens=60,
            temperature=0.6,
        )
        samples.append(_ms(t))
        print(f"  [LLM-simple run {i+1}] {samples[-1]}ms")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 2. LLM latency — tool-calling turn (submit_booking)
# ─────────────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "submit_booking",
            "description": "Book a home service for the caller.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_type": {"type": "string"},
                    "location": {"type": "string"},
                    "preferred_time": {"type": "string"},
                },
                "required": ["service_type", "location", "preferred_time"],
            },
        },
    }
]


async def bench_llm_tool_call(client) -> list[int]:
    samples: list[int] = []
    for i in range(RUNS):
        t = time.perf_counter()
        await client.chat.completions.create(
            model=OPENAI_CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *BOOKING_MESSAGES,
            ],
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=150,
            temperature=0.6,
        )
        samples.append(_ms(t))
        print(f"  [LLM-tool  run {i+1}] {samples[-1]}ms")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 3. TTS latency — synthesize a short confirmation sentence
# ─────────────────────────────────────────────────────────────────────────────

TTS_TEXTS = [
    "Your AC repair booking is confirmed for tomorrow at 6 PM in Manama.",
    "Sure, let me check that booking status for you right now.",
]


async def bench_tts(client) -> list[int]:
    samples: list[int] = []
    for i in range(RUNS):
        text = TTS_TEXTS[i % len(TTS_TEXTS)]
        t = time.perf_counter()
        response = await client.audio.speech.create(
            model=OPENAI_TTS_MODEL,
            voice=OPENAI_TTS_VOICE,
            input=text,
            response_format="mp3",
        )
        _ = response.content  # ensure body is received
        samples.append(_ms(t))
        print(f"  [TTS       run {i+1}] {samples[-1]}ms  ({len(text)} chars)")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 3b. STT latency — transcribe a short audio clip via Whisper
# ─────────────────────────────────────────────────────────────────────────────

def _make_sample_wav() -> bytes:
    """Generate a minimal WAV file with 1 second of silence (stand-in for real speech)."""
    import io, wave, struct
    sample_rate = 16000
    num_samples = sample_rate  # 1 second
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # low-level noise so Whisper sees something to process
        import random
        frames = struct.pack(f"<{num_samples}h", *[random.randint(-100, 100) for _ in range(num_samples)])
        wf.writeframes(frames)
    return buf.getvalue()


async def bench_stt(client) -> list[int]:
    import io
    samples: list[int] = []
    wav_bytes = _make_sample_wav()
    for i in range(RUNS):
        bio = io.BytesIO(wav_bytes)
        bio.name = "test.wav"
        t = time.perf_counter()
        await client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=bio,
            language="en",
        )
        samples.append(_ms(t))
        print(f"  [STT       run {i+1}] {samples[-1]}ms")
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# 4. End-to-end webhook latency via in-process TestClient
# ─────────────────────────────────────────────────────────────────────────────

async def bench_e2e_webhook() -> dict[str, list[int]]:
    """Benchmark the full Vonage webhook pipeline using FastAPI TestClient."""
    import httpx
    from fastapi.testclient import TestClient

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.main import app

    results: dict[str, list[int]] = {
        "start_session": [],
        "simple_turn": [],
        "booking_turn": [],
    }

    with TestClient(app) as client:
        for i in range(RUNS):
            call_id = str(uuid.uuid4())
            endpoint = "/api/v1/telephony/webhook/inbound"
            base = {"from": "+97300000001", "to": "+97300000002", "uuid": call_id}

            # start session (greeting)
            t = time.perf_counter()
            r = client.post(endpoint, json=base)
            elapsed = _ms(t)
            results["start_session"].append(elapsed)
            print(f"  [E2E start_session run {i+1}] {elapsed}ms  status={r.status_code}")

            # simple follow-up (no tools)
            t = time.perf_counter()
            r = client.post(endpoint, json={**base, "speech": {"results": [{"text": "What services do you offer?"}]}})
            elapsed = _ms(t)
            results["simple_turn"].append(elapsed)
            print(f"  [E2E simple_turn   run {i+1}] {elapsed}ms  status={r.status_code}")

            # booking turn (triggers submit_booking tool)
            t = time.perf_counter()
            r = client.post(endpoint, json={**base, "speech": {"results": [{"text": "I want to book AC repair in Manama tomorrow at 6 PM"}]}})
            elapsed = _ms(t)
            results["booking_turn"].append(elapsed)
            print(f"  [E2E booking_turn  run {i+1}] {elapsed}ms  status={r.status_code}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 5. Live server latency (optional — needs server running on :8000)
# ─────────────────────────────────────────────────────────────────────────────

async def bench_live_server(base_url: str) -> dict[str, list[int]]:
    import httpx

    results: dict[str, list[int]] = {
        "start_session": [],
        "simple_turn": [],
        "booking_turn": [],
    }
    endpoint = f"{base_url.rstrip('/')}/api/v1/telephony/webhook/inbound"

    async with httpx.AsyncClient(timeout=60) as client:
        for i in range(RUNS):
            call_id = str(uuid.uuid4())
            base = {"from": "+97300000001", "to": "+97300000002", "uuid": call_id}

            t = time.perf_counter()
            r = await client.post(endpoint, json=base)
            elapsed = _ms(t)
            results["start_session"].append(elapsed)
            print(f"  [LIVE start_session run {i+1}] {elapsed}ms  status={r.status_code}")

            t = time.perf_counter()
            r = await client.post(endpoint, json={**base, "speech": {"results": [{"text": "What services do you offer?"}]}})
            elapsed = _ms(t)
            results["simple_turn"].append(elapsed)
            print(f"  [LIVE simple_turn   run {i+1}] {elapsed}ms  status={r.status_code}")

            t = time.perf_counter()
            r = await client.post(endpoint, json={**base, "speech": {"results": [{"text": "I want to book AC repair in Manama tomorrow at 6 PM"}]}})
            elapsed = _ms(t)
            results["booking_turn"].append(elapsed)
            print(f"  [LIVE booking_turn  run {i+1}] {elapsed}ms  status={r.status_code}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 6. OpenAI Realtime WebSocket — connection + session.update round-trip
# ─────────────────────────────────────────────────────────────────────────────

async def bench_realtime_connect() -> list[int]:
    try:
        import websockets.asyncio.client as ws_client
    except ImportError:
        print("  websockets not installed — skip")
        return []

    samples: list[int] = []
    url = f"wss://api.openai.com/v1/realtime?model={OPENAI_REALTIME_MODEL}"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}

    for i in range(RUNS):
        t = time.perf_counter()
        try:
            async with ws_client.connect(url, additional_headers=headers, open_timeout=10) as ws:
                connect_ms = _ms(t)

                # Send session.update and wait for session.updated ack
                t2 = time.perf_counter()
                await ws.send(json.dumps({
                    "type": "session.update",
                    "session": {
                        "modalities": ["audio", "text"],
                        "instructions": SYSTEM_PROMPT,
                        "voice": "alloy",
                        "input_audio_format": "g711_ulaw",
                        "output_audio_format": "g711_ulaw",
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 200,
                            "silence_duration_ms": 300,
                        },
                        "max_response_output_tokens": 150,
                    },
                }))

                # Wait for session.updated or error event
                session_update_ms = None
                async for raw in ws:
                    evt = json.loads(raw)
                    if evt.get("type") in ("session.updated", "error"):
                        session_update_ms = _ms(t2)
                        break

                total_ms = _ms(t)
                samples.append(total_ms)
                print(
                    f"  [Realtime run {i+1}] connect={connect_ms}ms  "
                    f"session.update={session_update_ms}ms  total={total_ms}ms"
                )
        except Exception as exc:
            print(f"  [Realtime run {i+1}] FAILED: {exc}")

    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Voice agent latency benchmark")
    p.add_argument("--realtime", action="store_true", help="Include OpenAI Realtime WebSocket benchmark")
    p.add_argument("--live-server", metavar="URL", nargs="?", const="http://127.0.0.1:8000",
                   help="Test against a running server (default: http://127.0.0.1:8000)")
    p.add_argument("--skip-openai", action="store_true", help="Skip real OpenAI API calls")
    p.add_argument("--skip-e2e", action="store_true", help="Skip in-process end-to-end test")
    return p.parse_args()


async def main() -> None:
    args = parse_args()

    if not OPENAI_API_KEY and not args.skip_openai:
        print("WARNING: OPENAI_API_KEY not set — skipping real API benchmarks")
        args.skip_openai = True

    print("=" * 65)
    print("VOICE AGENT LATENCY BENCHMARK")
    print(f"  chat model  : {OPENAI_CHAT_MODEL}")
    print(f"  tts model   : {OPENAI_TTS_MODEL}")
    print(f"  realtime    : {OPENAI_REALTIME_MODEL}")
    print(f"  runs/test   : {RUNS}")
    print("=" * 65)

    report: dict[str, Any] = {}

    # ── Real OpenAI API calls ──────────────────────────────────────
    if not args.skip_openai:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=OPENAI_API_KEY)

        print("\n[1] LLM simple conversation (gpt-4o, no tools)")
        llm_simple = await bench_llm_simple(client)
        report["llm_simple"] = llm_simple

        print("\n[2] LLM tool-calling turn (submit_booking)")
        llm_tool = await bench_llm_tool_call(client)
        report["llm_tool"] = llm_tool

        print("\n[3] TTS synthesis (gpt-4o-mini-tts)")
        tts = await bench_tts(client)
        report["tts"] = tts

        print("\n[3b] STT transcription (gpt-4o-mini-transcribe, 1s audio)")
        stt = await bench_stt(client)
        report["stt"] = stt

        if args.realtime:
            print("\n[4] OpenAI Realtime WebSocket connect + session.update")
            realtime = await bench_realtime_connect()
            report["realtime_connect"] = realtime
    else:
        print("\n[1-3] OpenAI API benchmarks SKIPPED (--skip-openai or no key)")

    # ── In-process end-to-end ──────────────────────────────────────
    if not args.skip_e2e:
        print("\n[5] End-to-end via FastAPI TestClient (real LLM + TTS)")
        e2e = await bench_e2e_webhook()
        report["e2e"] = e2e
    else:
        print("\n[5] End-to-end SKIPPED (--skip-e2e)")

    # ── Live server ────────────────────────────────────────────────
    if args.live_server:
        print(f"\n[6] Live server benchmark against {args.live_server}")
        live = await bench_live_server(args.live_server)
        report["live"] = live

    # ── Summary table ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)

    if "llm_simple" in report:
        print(f"LLM simple (no tools)  : {_stats(report['llm_simple'])}")
    if "llm_tool" in report:
        print(f"LLM tool-call          : {_stats(report['llm_tool'])}")
    if "tts" in report:
        print(f"TTS synthesis          : {_stats(report['tts'])}")
    if "stt" in report:
        print(f"STT transcription      : {_stats(report['stt'])}")
    if "realtime_connect" in report:
        print(f"Realtime WS connect    : {_stats(report['realtime_connect'])}")

    if "e2e" in report:
        e = report["e2e"]
        print(f"E2E start_session      : {_stats(e['start_session'])}")
        print(f"E2E simple turn        : {_stats(e['simple_turn'])}")
        print(f"E2E booking turn       : {_stats(e['booking_turn'])}")

    if "live" in report:
        lv = report["live"]
        print(f"LIVE start_session     : {_stats(lv['start_session'])}")
        print(f"LIVE simple turn       : {_stats(lv['simple_turn'])}")
        print(f"LIVE booking turn      : {_stats(lv['booking_turn'])}")

    print("=" * 65)

    # Latency budget analysis
    if "llm_simple" in report and "tts" in report:
        avg_llm = sum(report["llm_simple"]) // len(report["llm_simple"])
        avg_tts = sum(report["tts"]) // len(report["tts"])
        avg_stt = (sum(report["stt"]) // len(report["stt"])) if report.get("stt") else None
        stt_label = f"~{avg_stt}ms  [measured]" if avg_stt else "~200-400ms  [not benchmarked]"
        stt_val = avg_stt or 300
        print("\nHTTP pipeline breakdown (old path, per turn):")
        print(f"  STT transcription  : {stt_label}")
        print(f"  LLM (gpt-4o)       : ~{avg_llm}ms  [measured]")
        print(f"  TTS synthesis      : ~{avg_tts}ms  [measured]")
        print(f"  Total per turn     : ~{stt_val + avg_llm + avg_tts}ms  ({(stt_val + avg_llm + avg_tts)/1000:.1f}s)")

        print("\nRealtime API breakdown (new path):")
        print(f"  VAD silence_duration_ms  300ms   [fixed cost]")
        print(f"  OpenAI audio→text→audio  150-400ms  [Realtime internal]")
        print(f"  Network round-trip       30-80ms")
        if "realtime_connect" in report and report["realtime_connect"]:
            avg_rt = sum(report["realtime_connect"]) // len(report["realtime_connect"])
            print(f"  WS connect overhead      ~{avg_rt}ms  [measured]")
        print(f"  Total Realtime path  480-780ms  (perceived ~300ms with ack tokens)")

    print()


if __name__ == "__main__":
    asyncio.run(main())
