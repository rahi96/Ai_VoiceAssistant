from functools import lru_cache
from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    environment: str = Field(default="development", alias="ENVIRONMENT", description="Environment name")
    api_v1_prefix: str = Field(default="/api/v1")

    backend_base_url: AnyHttpUrl = Field(default="http://localhost:9000", alias="BACKEND_BASE_URL")
    backend_api_key: str = Field(default="dev-backend-key", alias="BACKEND_API_KEY")
    ai_service_jwt_secret: str | None = Field(default=None, alias="AI_SERVICE_JWT_SECRET")
    ai_service_issuer: str | None = Field(default=None, alias="AI_SERVICE_ISSUER")
    google_client_id: str | None = Field(default=None, alias="CLIENT_ID")
    google_client_secret: str | None = Field(default=None, alias="CLIENT_SECRET")
    calendly_client_id: str | None = Field(default=None, alias="CALENDLY_CLIENT_ID")
    calendly_client_secret: str | None = Field(default=None, alias="CALENDLY_CLIENT_SECRET")

    openai_api_key: str = Field(default="dev-openai-key", alias="OPENAI_API_KEY")
    openai_tts_model: str = Field(default="gpt-4o-mini-tts", alias="OPENAI_TTS_MODEL")
    openai_tts_voice: str = Field(default="alloy", alias="OPENAI_TTS_VOICE")
    openai_tts_instructions: str | None = Field(default=None, alias="OPENAI_TTS_INSTRUCTIONS")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    # Deprecated: speech generation now uses OpenAI TTS. Kept so old .env files do not break.
    elevenlabs_api_key: str = Field(default="dev-elevenlabs-key", alias="ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = Field(default="dev-voice-id", alias="ELEVENLABS_VOICE_ID")

    # Twilio (primary telephony provider)
    twilio_account_sid: str = Field(default="", alias="TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = Field(default="", alias="TWILIO_AUTH_TOKEN")
    twilio_phone_number: str = Field(default="", alias="TWILIO_PHONE_NUMBER")
    twilio_websocket_url: str = Field(default="", alias="TWILIO_WEBSOCKET_URL")
    public_base_url: str = Field(default="", alias="PUBLIC_BASE_URL")
    twilio_validate_signature: bool = Field(default=False, alias="TWILIO_VALIDATE_SIGNATURE")

    # Legacy Vonage settings (kept for backward compat)
    vonage_api_key: str = Field(default="dev-vonage-key", alias="VONAGE_API_KEY")
    vonage_api_secret: str = Field(default="dev-vonage-secret", alias="VONAGE_API_SECRET")
    vonage_application_id: str = Field(default="dev-vonage-app", alias="VONAGE_APPLICATION_ID")
    vonage_private_key: str = Field(default="dev-vonage-private-key", alias="VONAGE_PRIVATE_KEY")

    request_timeout: int = Field(default=15, description="HTTP client timeout seconds", alias="REQUEST_TIMEOUT")
    context_refresh_ttl_seconds: int = Field(default=60, alias="CONTEXT_REFRESH_TTL_SECONDS")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    local_test_mode: bool = Field(default=False, alias="LOCAL_TEST_MODE")
    dashboard_revenue_this_month: float = Field(default=0.0, alias="DASHBOARD_REVENUE_THIS_MONTH")
    twilio_cost_per_minute: float = Field(default=0.013, alias="TWILIO_COST_PER_MINUTE")
    openai_input_cost_per_1m_tokens: float = Field(default=5.0, alias="OPENAI_INPUT_COST_PER_1M_TOKENS")
    openai_output_cost_per_1m_tokens: float = Field(default=15.0, alias="OPENAI_OUTPUT_COST_PER_1M_TOKENS")
    elevenlabs_cost_per_1k_chars: float = Field(default=0.30, alias="ELEVENLABS_COST_PER_1K_CHARS")

    # OpenAI Realtime API (for sub-500ms voice latency via Twilio Media Streams)
    openai_realtime_model: str = Field(default="gpt-realtime-2025-08-28", alias="OPENAI_REALTIME_MODEL")
    openai_realtime_voice: str = Field(default="alloy", alias="OPENAI_REALTIME_VOICE")
    use_realtime_api: bool = Field(default=False, alias="USE_REALTIME_API")

    # Redis for session persistence (falls back to in-memory when None)
    redis_url: str | None = Field(default=None, alias="REDIS_URL")

    # MongoDB for persistent phone-number routing (falls back to in-memory when None)
    mongodb_url: str | None = Field(default=None, alias="MONGODB_URL")
    mongodb_database: str = Field(default="ai_voice_service", alias="MONGODB_DATABASE")
    mongodb_routing_collection: str = Field(default="phone_routing", alias="MONGODB_ROUTING_COLLECTION")

    # CORS origins for frontend integration
    cors_origins: str = Field(default="*", alias="CORS_ORIGINS", description="Comma-separated allowed origins")

    # Webhook verification secret (Twilio auth_token is used for Twilio sig verification)
    vonage_webhook_secret: str | None = Field(default=None, alias="VONAGE_WEBHOOK_SECRET")

    # API auth token for management endpoints
    api_auth_token: str | None = Field(default=None, alias="API_AUTH_TOKEN")

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[arg-type]
