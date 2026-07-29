"""OpenAI Realtime API WebSocket bridge for sub-500ms voice latency.

Connects Twilio Media Streams directly to the OpenAI Realtime API,
eliminating the sequential STT → LLM → TTS HTTP pipeline.

Audio format: audio/pcmu (G.711 μ-law 8kHz) — native to Twilio Media Streams
and accepted by the OpenAI Realtime API GA release (gpt-realtime-2025-08-28+).
Zero transcoding required in either direction.

Session schema: GA release (2025) uses nested audio config and requires
session.type="realtime". The old beta flat schema is no longer supported.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import websockets.asyncio.client as ws_client
import websockets.exceptions as ws_exc
from websockets.connection import State as _WsState
from loguru import logger

from src.core.services.openai import TOOLS

# Convert from chat-completions format to Realtime API format (unchanged in GA)
REALTIME_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": tool["function"]["name"],
        "description": tool["function"]["description"],
        "parameters": tool["function"]["parameters"],
    }
    for tool in TOOLS
]

_REALTIME_URL = "wss://api.openai.com/v1/realtime"


class RealtimeSession:
    """Manages a single OpenAI Realtime API WebSocket session for one call."""

    def __init__(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        voice: str = "alloy",
        audio_format: str = "audio/pcmu",
        sample_rate: int | None = None,
        enable_input_transcription: bool = False,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._system_prompt = system_prompt
        self._voice = voice
        # audio_format: "audio/pcmu" (G.711 μ-law, Twilio native — no rate) or
        # "audio/pcm" (16-bit PCM — requires sample_rate, e.g. 24000 for local mic tests).
        self._audio_format = audio_format
        self._sample_rate = sample_rate
        self._enable_input_transcription = enable_input_transcription
        self._ws: ws_client.ClientConnection | None = None
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._closed = False

    def _audio_format_dict(self) -> dict[str, Any]:
        fmt: dict[str, Any] = {"type": self._audio_format}
        if self._sample_rate is not None:
            fmt["rate"] = self._sample_rate
        return fmt

    async def connect(self) -> None:
        url = f"{_REALTIME_URL}?model={self._model}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        self._ws = await ws_client.connect(url, additional_headers=headers)
        logger.info("OpenAI Realtime WebSocket connected", model=self._model)

        await self._configure_session()
        asyncio.create_task(self._receive_loop())

    async def _configure_session(self) -> None:
        """Configure the session using the GA API schema (gpt-realtime-2025-08-28+).

        Key differences from old beta:
        - session.type = "realtime" is required
        - Audio config is nested under session.audio.input / session.audio.output
        - Format is {"type": "audio/pcmu"} — G.711 μ-law, Twilio's native format
        - output_modalities replaces modalities
        - turn_detection moves into audio.input
        """
        audio_input: dict[str, Any] = {
            "format": self._audio_format_dict(),
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.5,
                # Tuned for low latency: respond ~200ms after the caller stops,
                # with instant barge-in when the caller starts talking again.
                "prefix_padding_ms": 150,
                "silence_duration_ms": 200,
                "create_response": True,
                "interrupt_response": True,
            },
        }
        if self._enable_input_transcription:
            audio_input["transcription"] = {"model": "gpt-4o-mini-transcribe"}

        await self._send({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": self._system_prompt,
                "tools": REALTIME_TOOLS,
                "tool_choice": "auto",
                "output_modalities": ["audio"],
                "audio": {
                    "input": audio_input,
                    "output": {
                        "format": self._audio_format_dict(),
                        "voice": self._voice,
                    },
                },
            },
        })

    async def _receive_loop(self) -> None:
        try:
            async for raw in self._ws:
                event = json.loads(raw)
                await self._event_queue.put(event)
        except ws_exc.ConnectionClosed:
            logger.info("OpenAI Realtime WebSocket closed")
        except Exception:
            logger.exception("OpenAI Realtime receive loop error")
        finally:
            self._closed = True
            await self._event_queue.put({"type": "_closed"})

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            event = await self._event_queue.get()
            if event.get("type") == "_closed":
                break
            yield event

    async def send_audio(self, base64_pcmu_audio: str) -> None:
        """Send a base64-encoded G.711 μ-law audio chunk from Twilio."""
        await self._send({
            "type": "input_audio_buffer.append",
            "audio": base64_pcmu_audio,
        })

    async def send_tool_result(self, call_id: str, output: dict[str, Any]) -> None:
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(output, ensure_ascii=False),
            },
        })
        await self._send({"type": "response.create"})

    async def send_acknowledgement(self, text: str) -> None:
        """Inject an immediate spoken acknowledgement before a tool call completes."""
        await self._send({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
            },
        })
        await self._send({"type": "response.create"})

    async def close(self) -> None:
        self._closed = True
        if self._ws and self._ws.state is _WsState.OPEN:
            await self._ws.close()

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._ws and self._ws.state is _WsState.OPEN:
            await self._ws.send(json.dumps(payload))

    async def __aenter__(self) -> RealtimeSession:
        await self.connect()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
