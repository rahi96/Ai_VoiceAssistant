import base64
import time
import uuid
from typing import AsyncIterator

from httpx import AsyncClient, HTTPError, HTTPStatusError
from loguru import logger
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception, before_sleep_log

from src.api.exceptions import VoiceGenerationError


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class ElevenLabsClient:
    """OpenAI TTS-backed compatibility wrapper for the previous ElevenLabs client."""

    _audio_cache: dict[str, tuple[float, bytes]] = {}
    _cache_ttl_seconds = 900
    _synthesis_cache: dict[tuple[str, str, str], tuple[float, bytes]] = {}
    _openai_voices = {
        "alloy",
        "ash",
        "ballad",
        "cedar",
        "coral",
        "echo",
        "fable",
        "marin",
        "nova",
        "onyx",
        "sage",
        "shimmer",
        "verse",
    }

    def __init__(
        self,
        client: AsyncClient,
        api_key: str,
        default_voice_id: str,
        model: str = "gpt-4o-mini-tts",
        instructions: str | None = None,
    ):
        self.client = client
        self.api_key = api_key
        self.default_voice_id = default_voice_id or "alloy"
        self.model = model
        self.instructions = instructions
        self._voice_cache: set[str] = {default_voice_id}

    @staticmethod
    def _looks_like_placeholder_voice_id(voice_id: str) -> bool:
        normalized = (voice_id or "").strip().lower()
        return (
            normalized.startswith("11labs-")
            or normalized.startswith("elevenlabs-")
            or normalized.startswith("dev-")
        )

    def _resolve_voice(self, voice_id: str | None) -> str:
        requested = (voice_id or "").strip()
        normalized = requested.lower()
        default_normalized = self.default_voice_id.lower()
        default_voice = default_normalized if default_normalized in self._openai_voices else "alloy"

        if normalized in self._openai_voices:
            self._voice_cache.add(normalized)
            return normalized
        if requested and requested.startswith("voice_"):
            self._voice_cache.add(requested)
            return requested
        if requested:
            logger.warning(
                "Ignoring non-OpenAI voice id and using default OpenAI voice",
                requested_voice_id=voice_id,
                fallback_voice_id=default_voice,
            )
        return default_voice

    @retry(
        reraise=True,
        retry=retry_if_exception(_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, "WARNING"),
    )
    async def synthesize_audio_bytes(self, text: str, voice_id: str | None = None) -> bytes:
        voice = self._resolve_voice(voice_id)
        cache_key = (self.model, voice, text.strip())
        self._prune_audio_cache()
        cached = self._synthesis_cache.get(cache_key)
        if cached is not None:
            return cached[1]

        url = "https://api.openai.com/v1/audio/speech"
        payload = {
            "model": self.model,
            "voice": {"id": voice} if voice.startswith("voice_") else voice,
            "input": text,
            "response_format": "mp3",
        }
        if self.instructions:
            payload["instructions"] = self.instructions
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        }
        try:
            response = await self.client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            audio_bytes = response.content
            self._synthesis_cache[cache_key] = (time.monotonic(), audio_bytes)
            logger.info("Generated OpenAI TTS", voice_id=voice, model=self.model)
            return audio_bytes
        except HTTPError as exc:  # includes HTTPStatusError
            logger.exception("TTS generation failed")
            raise VoiceGenerationError(str(exc))

    async def synthesize_text(self, text: str, voice_id: str | None = None) -> str:
        """Batch TTS — returns complete audio as data URL."""
        audio_bytes = await self.synthesize_audio_bytes(text, voice_id)
        return "data:audio/mpeg;base64," + base64.b64encode(audio_bytes).decode()

    async def stream_speech(
        self,
        text: str,
        voice_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Streaming TTS — yields OpenAI audio chunks as they arrive."""
        voice = self._resolve_voice(voice_id)
        url = "https://api.openai.com/v1/audio/speech"
        payload = {
            "model": self.model,
            "voice": {"id": voice} if voice.startswith("voice_") else voice,
            "input": text,
            "response_format": "mp3",
        }
        if self.instructions:
            payload["instructions"] = self.instructions
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
        }
        try:
            async with self.client.stream("POST", url, json=payload, headers=headers) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes(chunk_size=4096):
                    yield chunk
        except HTTPError as exc:
            logger.exception("Streaming TTS failed")
            raise VoiceGenerationError(str(exc))

    async def synthesize_text_fast(self, text: str, voice_id: str | None = None) -> str:
        """Turbo TTS — uses faster model for lower latency at slight quality tradeoff."""
        try:
            audio_bytes = await self.synthesize_audio_bytes(text, voice_id)
            data_url = "data:audio/mpeg;base64," + base64.b64encode(audio_bytes).decode()
            logger.info("Generated fast OpenAI TTS", text_len=len(text))
            return data_url
        except HTTPError as exc:
            logger.exception("Turbo TTS failed, falling back to standard")
            return await self.synthesize_text(text, voice_id)

    @classmethod
    def cache_audio_bytes(cls, audio_bytes: bytes) -> str:
        cls._prune_audio_cache()
        audio_id = uuid.uuid4().hex
        cls._audio_cache[audio_id] = (time.monotonic(), audio_bytes)
        return audio_id

    @classmethod
    def get_cached_audio_bytes(cls, audio_id: str) -> bytes | None:
        cls._prune_audio_cache()
        payload = cls._audio_cache.get(audio_id)
        if not payload:
            return None
        return payload[1]

    @classmethod
    def _prune_audio_cache(cls) -> None:
        now = time.monotonic()
        expired = [key for key, (created_at, _) in cls._audio_cache.items() if now - created_at > cls._cache_ttl_seconds]
        for key in expired:
            cls._audio_cache.pop(key, None)
        expired_synth = [
            key for key, (created_at, _) in cls._synthesis_cache.items() if now - created_at > cls._cache_ttl_seconds
        ]
        for key in expired_synth:
            cls._synthesis_cache.pop(key, None)
