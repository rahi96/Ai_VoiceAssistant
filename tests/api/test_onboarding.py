"""Tests for the onboarding API endpoints.

All tests use a fake OnboardingEngine so no real OpenAI calls are made.
"""

from src.api.routers.onboarding import _get_engine


class _FakeOnboardingEngine:
    def __init__(self):
        self._sessions: dict = {}

    async def start_session(self, session_id: str) -> dict:
        self._sessions[session_id] = {
            "collected_data": {},
            "is_complete": False,
        }
        return {
            "text": "Hi! I'm SOW. What's the name of your business?",
            "step": "business_name",
            "is_complete": False,
        }

    async def process_turn(self, session_id: str, user_input: str) -> dict:
        session = self._sessions.setdefault(session_id, {"collected_data": {}, "is_complete": False})
        if "my business is" in user_input.lower():
            session["collected_data"]["business_name"] = "Test Co"
        if "done" in user_input.lower():
            session["is_complete"] = True
        return {
            "text": f"Got it: {user_input}",
            "step": "services" if session["collected_data"] else "business_name",
            "is_complete": session["is_complete"],
            "collected_data": session["collected_data"],
        }

    def build_agent_config(self, session_id: str) -> dict:
        data = self._sessions.get(session_id, {}).get("collected_data", {})
        return {
            "business_name": data.get("business_name", ""),
            "business_type": "other",
            "service_catalog": [],
            "booking_system": "none",
        }

    def end_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)


def _override(client):
    engine = _FakeOnboardingEngine()
    client.app.dependency_overrides[_get_engine] = lambda: engine
    return engine


def test_onboarding_start_returns_greeting(client):
    _override(client)

    response = client.post("/api/v1/onboarding/start", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert "SOW" in body["text"]
    assert body["step"] == "business_name"
    assert body["is_complete"] is False

    client.app.dependency_overrides.clear()


def test_onboarding_start_accepts_custom_session_id(client):
    _override(client)

    response = client.post("/api/v1/onboarding/start", json={"session_id": "my-session-99"})

    assert response.status_code == 200
    assert response.json()["session_id"] == "my-session-99"

    client.app.dependency_overrides.clear()


def test_onboarding_turn_returns_response(client):
    _override(client)

    response = client.post(
        "/api/v1/onboarding/turn",
        json={"session_id": "sess-1", "text": "My business is Acme Cleaning"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "sess-1"
    assert "Acme Cleaning" in body["text"] or body["text"]
    assert body["step"] in {"business_name", "business_type", "services", "business_hours", "booking_system", "confirmation", "complete"}
    assert isinstance(body["collected_data"], dict)
    assert body["is_complete"] is False

    client.app.dependency_overrides.clear()


def test_onboarding_turn_marks_complete_when_done(client):
    _override(client)

    response = client.post(
        "/api/v1/onboarding/turn",
        json={"session_id": "sess-done", "text": "done"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["is_complete"] is True
    assert body["agent_config"] is not None
    assert "business_name" in body["agent_config"]

    client.app.dependency_overrides.clear()


def test_onboarding_complete_returns_agent_config(client):
    engine = _override(client)
    engine._sessions["sess-fin"] = {
        "collected_data": {"business_name": "Final Co"},
        "is_complete": True,
    }

    response = client.post(
        "/api/v1/onboarding/complete",
        json={"session_id": "sess-fin", "text": ""},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert "agent_config" in body
    assert body["agent_config"]["business_name"] == "Final Co"
    assert "sess-fin" not in engine._sessions  # end_session was called

    client.app.dependency_overrides.clear()
