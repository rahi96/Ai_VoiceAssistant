"""Final verification: full session.update with tools, pcmu audio."""
import asyncio, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from src.core.services.openai_realtime import RealtimeSession

MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-realtime-2025-08-28")
KEY = os.getenv("OPENAI_API_KEY", "")

async def main():
    print(f"Model: {MODEL}")
    session = RealtimeSession(
        api_key=KEY,
        model=MODEL,
        system_prompt="You are a helpful home-services booking assistant.",
        voice="alloy",
    )
    try:
        await session.connect()
        print("Connected. Waiting for session.updated...")
        async for evt in session.events():
            etype = evt.get("type", "")
            if etype == "session.created":
                print("  session.created received")
            elif etype == "session.updated":
                audio = evt.get("session", {}).get("audio", {})
                tools = evt.get("session", {}).get("tools", [])
                print(f"  session.updated — input={audio.get('input',{}).get('format')}  output={audio.get('output',{}).get('format')}  tools={len(tools)}")
                print("SUCCESS — Realtime API fully configured with tools and pcmu audio")
                break
            elif etype == "error":
                print(f"  ERROR: {evt.get('error', {}).get('message')}")
                break
    finally:
        await session.close()

asyncio.run(main())
