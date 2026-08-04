"""Where CallSid actually comes from, and how USE_REALTIME_API changes the flow.

The app never generates a SID. Twilio generates CallSid/StreamSid and sends them;
these tests pin down exactly which code path reads them.
"""

import pytest
from fastapi.testclient import TestClient

from src.api import deps
from src.config import Settings
from src.main import app


class _Sessions:
    async def get(self, call_id):
        return None


class _RecordingEngine:
    def __init__(self):
        self.started_call_ids: list[str] = []
        self.ended_call_ids: list[str] = []
        self.sessions = _Sessions()

    async def has_session(self, call_id: str) -> bool:
        return False

    async def start_session(self, call_id: str, agent_id=None, caller_number=None,
                            called_number=None, synthesize_greeting_audio=True, is_test=False):
        self.started_call_ids.append(call_id)
        return {"text": "hello", "audio_url": ""}

    async def process_user_input(self, call_id: str, transcribed_text: str, agent_id=None):
        return {"action": "speak", "text_to_speak": "ok", "transfer_number": None}

    async def end_call(self, call_id: str) -> None:
        self.ended_call_ids.append(call_id)


class _FakeBackend:
    async def resolve_agent_id_for_inbound(self, to_number: str):
        return "agent-1"


def _make_client(engine, **settings_overrides):
    """Client with a fixed settings object so tests don't depend on the local .env.

    Settings fields all declare an alias, and model_config uses extra="ignore",
    so kwargs MUST be passed by alias (USE_REALTIME_API, not use_realtime_api) —
    field-name kwargs are silently dropped and the .env value wins instead.
    """
    base = {
        "USE_REALTIME_API": False,
        "PUBLIC_BASE_URL": "https://example.test",
        "TWILIO_VALIDATE_SIGNATURE": False,
    }
    base.update(settings_overrides)
    settings = Settings(**base)

    app.dependency_overrides[deps.get_conversation_engine] = lambda: engine
    app.dependency_overrides[deps.get_backend_client] = lambda: _FakeBackend()
    app.dependency_overrides[deps.get_settings_dep] = lambda: settings
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


# ── Classic (Gather) path: USE_REALTIME_API=false ────────────────────

def test_callsid_read_verbatim_from_form_field():
    """Twilio posts CallSid as a form field; the route reads it into call_id."""
    engine = _RecordingEngine()
    with _make_client(engine) as c:
        r = c.post("/api/v1/twilio/webhook/incoming",
                   data={"CallSid": "CAtest123", "From": "+100", "To": "+200"})

    assert r.status_code == 200
    assert engine.started_call_ids == ["CAtest123"]


def test_missing_callsid_falls_back_to_unknown_call():
    """The app does NOT generate a SID — omit CallSid and you get the fallback."""
    engine = _RecordingEngine()
    with _make_client(engine) as c:
        r = c.post("/api/v1/twilio/webhook/incoming", data={"From": "+100", "To": "+200"})

    assert r.status_code == 200
    assert engine.started_call_ids == ["unknown-call"]


def test_call_id_can_be_injected_via_query_param():
    """_request_value also reads query params, so ?sid= sets call_id with no body field."""
    engine = _RecordingEngine()
    with _make_client(engine) as c:
        r = c.post("/api/v1/twilio/webhook/incoming?sid=INJECTED", data={"From": "+100"})

    assert r.status_code == 200
    assert engine.started_call_ids == ["INJECTED"]


# ── Realtime path: USE_REALTIME_API=true ─────────────────────────────

def test_realtime_mode_returns_stream_twiml_and_starts_no_session():
    """With USE_REALTIME_API=true the HTTP route only hands back <Connect><Stream>.

    No session is created here — that happens in the media-stream WebSocket
    when Twilio sends the `start` event containing callSid/streamSid. So if the
    WebSocket never connects, no CallSid is ever processed anywhere.
    """
    engine = _RecordingEngine()
    with _make_client(engine, USE_REALTIME_API=True) as c:
        r = c.post("/api/v1/twilio/webhook/incoming",
                   data={"CallSid": "CAtest123", "From": "+100", "To": "+200"})

    assert r.status_code == 200
    assert "<Connect>" in r.text
    assert "wss://example.test/api/v1/twilio/media-stream" in r.text
    assert engine.started_call_ids == []          # <- nothing started in the HTTP path
    assert engine._pending_agent_ids == {"CAtest123": "agent-1"}


# ── Status webhook has no signature verification at all ──────────────

def test_status_webhook_ends_any_call_without_a_signature():
    """No X-Twilio-Signature sent, yet an arbitrary CallSid gets terminated.

    twilio_validate_signature only guards /webhook/incoming; /webhook/status
    never checks it, so this works even with validation switched on.
    """
    engine = _RecordingEngine()
    with _make_client(engine, TWILIO_VALIDATE_SIGNATURE=True) as c:
        r = c.post("/api/v1/twilio/webhook/status",
                   data={"CallSid": "CA-somebody-elses-live-call", "CallStatus": "completed"})

    assert r.status_code == 200
    assert engine.ended_call_ids == ["CA-somebody-elses-live-call"]
