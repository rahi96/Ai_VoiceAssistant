import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
models = client.models.list()
realtime = [m.id for m in models if "realtime" in m.id.lower()]
print("Available Realtime models:")
for m in sorted(realtime):
    print(f"  {m}")
