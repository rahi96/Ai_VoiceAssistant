import asyncio
import json
from datetime import timedelta

import httpx

from src.core.services.backend_client import BackendClient
from src.core.services.calendly import CalendlyService
from src.core.services.google_workspace import GoogleWorkspaceService


BUSINESS_PAYLOAD = [
    {
        "id": 1,
        "owner": 2,
        "name": "Urban Glow Salon",
        "business_email": "contact@urbanglowsalon.com",
        "business_website": "https://urbanglowsalon.com",
        "description": (
            "Urban Glow Salon offers premium hair, nail, and spa services with a focus "
            "on personalized customer care and modern styling trends."
        ),
        "business_type": "salon & spa",
        "services": [
            {
                "id": 1,
                "business": 1,
                "name": "Special haircut",
                "category_name": "hair cut",
                "description": "Personalized haircut and styling service.",
                "price": "500.00",
                "duration": 50,
                "allow_booking": True,
            }
        ],
        "faqs": [
            {
                "id": 1,
                "question": "Do I need an appointment?",
                "answer": "Appointments are recommended, but walk-ins are welcome depending on availability.",
            }
        ],
        "additional_info": [{"id": 1, "content": "It is a good business"}],
        "hours": [
            {"id": 3, "business": 1, "day": 3, "open_time": "04:00:22", "close_time": "09:00:22", "is_closed": False},
            {"id": 1, "business": 1, "day": 4, "open_time": "08:00:22", "close_time": "09:00:22", "is_closed": False},
        ],
        "policies": [
            {"id": 1, "policy_type": "cancellation", "content": "Please provide 24-hour notice for cancellations to avoid charges."},
            {"id": 2, "policy_type": "payment", "content": "We accept all major credit cards, cash, and mobile payment options."},
            {"id": 3, "policy_type": "deposit", "content": "A 30% deposit is required for bookings over 2 hours."},
        ],
        "address": "House 22, Road 15, Mirpur, Dhaka, Bangladesh",
        "timezone": "pacific",
        "subscription": {
            "subscription": {
                "id": 15,
                "active": True,
                "status": "active",
                "is_trial": False,
                "trial_end": None,
                "current_period_start": None,
                "current_period_end": None,
                "provider": "stripe",
                "created_at": "2026-04-21T03:01:05.557195Z",
                "allow_overage": False,
            },
            "features_and_usage": [
                {
                    "feature": {
                        "feature_identifier": "call_duration",
                        "value": "5.00",
                        "overage_price": "1.45",
                    },
                    "total_usage": 0,
                }
            ],
        },
        "integrations": [],
        "is_active": True,
    }
]

INTAKE_PAYLOAD = [
    {
        "business": 1,
        "question": "Are you currently pregnant or under medical treatment that may affect skin treatments?",
        "answer_type": "yes_no",
        "when_to_ask": "tagged_services",
        "specific_categories": [2],
        "is_required": True,
        "is_active": True,
        "disqualification_rules": [
            {
                "disqualifying_value": "yes",
                "message_to_caller": "Certain skin treatments may not be suitable during pregnancy or medical treatment. Please consult staff before booking.",
            }
        ],
    }
]

LANGUAGE_PAYLOAD = [
    {"business": 1, "language_code": "en", "is_selected": True, "is_default": True},
    {"business": 1, "language_code": "ar", "is_selected": True, "is_default": False},
]

VOICE_PAYLOAD = [
    {"business": 1, "language_code": "en", "voice_id": "voice-en-123", "is_selected": True},
    {"business": 1, "language_code": "ar", "voice_id": "voice-ar-456", "is_selected": True},
]

AGENTS_PAYLOAD = [
    {
        "id": 1,
        "voice": [
            {
                "id": 91,
                "agent": 1,
                "voice": {
                    "id": 14,
                    "provider": "elevenlabs",
                    "elevenlabs_voice_id": "voice-es-selected",
                    "name": "Belle",
                    "language": "es",
                },
                "is_active": True,
            }
        ],
        "language": [
            {"id": 13, "business": 1, "agent": 1, "language": "en", "is_greeting": True, "is_default": False},
            {"id": 14, "business": 1, "agent": 1, "language": "es", "is_greeting": True, "is_default": True},
        ],
        "greeting_message": "Hola, gracias por llamar a Urban Glow Salon. En que puedo ayudarte?",
        "multilingual_enabled": False,
    }
]


class _FakeRoutingStore:
    def __init__(self) -> None:
        self.assignments: dict[str, dict[str, str]] = {}
        self.phone_index: dict[str, str] = {}

    def bind_phone_number(self, *, agent_id: str, phone_number: str, phone_number_sid: str = "", friendly_name: str = ""):
        payload = {
            "agent_id": agent_id,
            "phone_number": phone_number,
            "phone_number_sid": phone_number_sid,
            "friendly_name": friendly_name,
        }
        self.assignments[agent_id] = payload
        self.phone_index[phone_number] = agent_id
        return payload

    def set_call_forwarding(self, *, agent_id: str, forwarding_number: str):
        self.assignments.setdefault(agent_id, {"agent_id": agent_id})
        self.assignments[agent_id]["forwarding_number"] = forwarding_number
        return {"agent_id": agent_id, "forwarding_number": forwarding_number}

    def get_phone_assignment(self, agent_id: str):
        return self.assignments.get(agent_id)

    def release_phone_number(self, *, agent_id: str | None = None, phone_number: str | None = None, phone_number_sid: str | None = None):
        if agent_id:
            assignment = self.assignments.pop(agent_id, None)
            if assignment and assignment.get("phone_number"):
                self.phone_index.pop(assignment["phone_number"], None)
            return assignment
        if phone_number:
            owner = self.phone_index.pop(phone_number, None)
            if owner:
                return self.assignments.pop(owner, None)
        return None

    def resolve_agent_id_for_inbound(self, phone_number: str):
        return self.phone_index.get(phone_number)


def _make_client() -> BackendClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/businesses/":
            return httpx.Response(200, json=BUSINESS_PAYLOAD)
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/api/business/businesses/",
        api_key="",
        local_test_mode=False,
    )


def _make_root_client() -> BackendClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/businesses/":
            return httpx.Response(200, json=BUSINESS_PAYLOAD)
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/",
        api_key="",
        local_test_mode=False,
    )


def _make_ai_business_client() -> BackendClient:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            auth = request.headers.get("Authorization", "")
            assert auth.startswith("Bearer ")
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "message": "Business retrieved successfully.",
                    "data": BUSINESS_PAYLOAD[0],
                },
            )
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )


def _make_ai_business_client_embedded_voice_only() -> BackendClient:
    embedded_payload = dict(BUSINESS_PAYLOAD[0])
    embedded_payload["agent"] = {
        "id": 1,
        "multilingual_enabled": False,
        "greeting_message": "Hi, this is Urban Glow Salon AI assistant.",
    }
    embedded_payload["agent_voice"] = {
        "id": 501,
        "agent": 1,
        "voice": "Sia",
        "elevenlabs_voice_id": "oO7sLA3dWfQXsKeSAjpA",
        "is_active": True,
    }
    embedded_payload["languages"] = [
        {"name": "en", "is_default": False},
        {"name": "ar", "is_default": True},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            auth = request.headers.get("Authorization", "")
            assert auth.startswith("Bearer ")
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "message": "Business retrieved successfully.",
                    "data": embedded_payload,
                },
            )
        # Simulate backend endpoints that are not accessible by API key.
        if url in {
            "http://example.test/api/agent/intake-questions/",
            "http://example.test/api/agent/languages/",
            "http://example.test/api/agent/agent-voices/",
            "http://example.test/api/agent/agents/",
        }:
            return httpx.Response(401, json={"detail": "User not found"})
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )


def _make_ai_business_client_with_business_id_only() -> BackendClient:
    business_payload = dict(BUSINESS_PAYLOAD[0])
    business_payload["id"] = 9001
    business_payload["agent"] = {"id": 45}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=45":
            return httpx.Response(200, json={"success": True, "data": business_payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    return BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )


def _make_ai_business_client_with_transient_business_failure() -> BackendClient:
    state = {"business_calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            state["business_calls"] += 1
            if state["business_calls"] == 1:
                return httpx.Response(200, json={"success": True, "data": BUSINESS_PAYLOAD[0]})
            return httpx.Response(500, json={"detail": "temporary backend failure"})
        if url in {
            "http://example.test/api/agent/intake-questions/",
            "http://example.test/api/agent/languages/",
            "http://example.test/api/agent/agent-voices/",
            "http://example.test/api/agent/agents/",
        }:
            return httpx.Response(401, json={"detail": "forbidden"})
        raise AssertionError(f"Unexpected URL: {url}")

    return BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )


def _make_google_booking_client() -> BackendClient:
    google_payload = dict(BUSINESS_PAYLOAD[0])
    google_payload["integrations"] = [
        {
            "provider": "google_calendar",
            "label": "Google Calendar",
            "is_connected": True,
            "access_token": "google-access-token",
            "refresh_token": "google-refresh-token",
        }
    ]
    created_event: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": google_payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        if url == "https://www.googleapis.com/calendar/v3/calendars/primary/events" and request.method == "POST":
            payload = json.loads(request.content.decode())
            created_event.update(
                {
                    "id": "evt_123",
                    "status": "confirmed",
                    "summary": payload["summary"],
                    "description": payload["description"],
                    "location": payload.get("location"),
                    "start": payload["start"],
                    "end": payload["end"],
                    "extendedProperties": payload["extendedProperties"],
                    "htmlLink": "https://calendar.google.com/event?eid=evt_123",
                }
            )
            return httpx.Response(200, json=created_event)
        if url.startswith("https://www.googleapis.com/calendar/v3/calendars/primary/events?") and request.method == "GET":
            query = request.url.params.get("privateExtendedProperty", "")
            private = (created_event.get("extendedProperties") or {}).get("private", {})
            if query == f"booking_ref={private.get('booking_ref')}" or query == f"short_booking_id={private.get('short_booking_id')}":
                return httpx.Response(200, json={"items": [created_event]})
            return httpx.Response(200, json={"items": []})
        if url == "https://www.googleapis.com/calendar/v3/calendars/primary/events/evt_123" and request.method == "PATCH":
            payload = json.loads(request.content.decode())
            if "start" in payload:
                created_event["start"] = payload["start"]
            if "end" in payload:
                created_event["end"] = payload["end"]
            if "location" in payload:
                created_event["location"] = payload["location"]
            if "description" in payload:
                created_event["description"] = payload["description"]
            return httpx.Response(200, json=created_event)
        if url == "https://www.googleapis.com/calendar/v3/calendars/primary/events/evt_123" and request.method == "DELETE":
            created_event["status"] = "cancelled"
            return httpx.Response(204)
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
        google_client_id="client-id",
        google_client_secret="client-secret",
    )


def _make_calendly_booking_client() -> BackendClient:
    calendly_payload = dict(BUSINESS_PAYLOAD[0])
    calendly_payload["integrations"] = [
        {
            "provider": "calendly",
            "label": "Calendly",
            "is_connected": True,
            "access_token": "calendly-access-token",
            "refresh_token": "calendly-refresh-token",
        }
    ]
    state: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": calendly_payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        if url == "https://api.calendly.com/users/me":
            return httpx.Response(
                200,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/users/user-123",
                        "current_organization": "https://api.calendly.com/organizations/org-123",
                        "timezone": "America/New_York",
                    }
                },
            )
        if url == "https://api.calendly.com/event_types?organization=https%3A%2F%2Fapi.calendly.com%2Forganizations%2Forg-123&count=100":
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {
                            "uri": "https://api.calendly.com/event_types/event-type-123",
                            "name": "Late Night Group Booking",
                            "slug": "late-night-group-booking",
                            "active": True,
                            "locations": [{"kind": "google_conference"}],
                        }
                    ]
                },
            )
        if url.startswith("https://api.calendly.com/event_type_available_times?"):
            return httpx.Response(
                200,
                json={
                    "collection": [
                        {
                            "start_time": "2026-04-28T21:30:00Z",
                            "status": "available",
                            "invitees_remaining": 1,
                        }
                    ]
                },
            )
        if url == "https://api.calendly.com/invitees" and request.method == "POST":
            state.update(
                {
                    "event_uuid": "event-123",
                    "event_uri": "https://api.calendly.com/scheduled_events/event-123",
                    "invitee_uri": "https://api.calendly.com/scheduled_events/event-123/invitees/invitee-123",
                }
            )
            return httpx.Response(
                201,
                json={
                    "resource": {
                        "uri": state["invitee_uri"],
                        "event": state["event_uri"],
                        "cancel_url": "https://calendly.com/cancellations/test",
                        "reschedule_url": "https://calendly.com/reschedulings/test",
                    }
                },
            )
        if url == "https://api.calendly.com/scheduled_events/event-123":
            return httpx.Response(
                200,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/event-123",
                        "name": "Late Night Group Booking",
                        "status": state.get("status", "active"),
                        "start_time": "2026-04-28T21:30:00Z",
                        "end_time": "2026-04-28T22:00:00Z",
                        "location": {"location": "Dhaka, Bangladesh"},
                    }
                },
            )
        if url == "https://api.calendly.com/scheduled_events/event-123/invitees/invitee-123":
            return httpx.Response(
                200,
                json={
                    "resource": {
                        "uri": "https://api.calendly.com/scheduled_events/event-123/invitees/invitee-123",
                        "cancel_url": "https://calendly.com/cancellations/test",
                        "reschedule_url": "https://calendly.com/reschedulings/test",
                    }
                },
            )
        if url == "https://api.calendly.com/scheduled_events/event-123/cancellation" and request.method == "POST":
            state["status"] = "canceled"
            return httpx.Response(200, json={"resource": {"status": "canceled"}})
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return BackendClient(
        client=client,
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
        calendly_client_id="cal-client-id",
        calendly_client_secret="cal-client-secret",
    )


def test_fetch_agent_config_from_business_catalog():
    backend = _make_client()
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.agent_id == "1"
    assert config.business_name == "Urban Glow Salon"
    assert config.service_catalog[0].name == "Special haircut"
    assert config.service_catalog[0].base_price == "500.00"
    assert config.cancellation_policy.startswith("Please provide 24-hour notice")
    assert "Do I need an appointment?" in config.faqs
    assert config.supported_languages == ["en", "es"]
    assert config.default_greeting_language == "es"
    assert config.language == "es"
    assert config.greeting.startswith("Hola, gracias por llamar")
    assert config.language_voice_map["es"] == "voice-es-selected"
    assert config.selected_voice_id == 14
    assert config.selected_language_id == 14
    assert config.subscription_policy.access_granted is True
    assert config.subscription_policy.features[0].feature_identifier == "call_duration"
    assert config.intake_questions[0].question.startswith("Are you currently pregnant")

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_sanitizes_unprofessional_greeting():
    payload = dict(BUSINESS_PAYLOAD[0])

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            custom = dict(AGENTS_PAYLOAD[0])
            custom["greeting_message"] = "How are you? How can I help you?"
            return httpx.Response(200, json=[custom])
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert "Urban Glow Salon" in config.greeting

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_from_api_root_base_url():
    backend = _make_root_client()
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.agent_id == "1"
    assert config.business_name == "Urban Glow Salon"
    assert config.supported_languages == ["en", "es"]
    assert config.language_voice_map["es"] == "voice-es-selected"
    assert config.selected_voice_id == 14

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_uses_ai_business_route_with_service_jwt():
    backend = _make_ai_business_client()
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.agent_id == "1"
    assert config.business_name == "Urban Glow Salon"
    assert config.selected_voice_id == 14
    assert config.selected_language_id == 14
    assert config.subscription_policy.access_granted is True

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_uses_embedded_ai_business_voice_when_agent_routes_unauthorized():
    backend = _make_ai_business_client_embedded_voice_only()
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.business_name == "Urban Glow Salon"
    assert config.default_greeting_language == "ar"
    assert config.supported_languages == ["en", "ar"]
    assert config.multilingual_enabled is False
    assert config.language_voice_map["ar"] == "oO7sLA3dWfQXsKeSAjpA"
    assert config.language_voice_map["en"] == "oO7sLA3dWfQXsKeSAjpA"
    assert "Urban Glow Salon" in config.greeting

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_stays_on_real_business_when_optional_agent_routes_are_unauthorized():
    backend = _make_ai_business_client_embedded_voice_only()

    first = asyncio.run(backend.fetch_agent_config("1"))
    second = asyncio.run(backend.fetch_agent_config("1"))

    assert first.agent_id == "1"
    assert first.business_name == "Urban Glow Salon"
    assert second.agent_id == "1"
    assert second.business_name == "Urban Glow Salon"

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_uses_requested_agent_id_when_business_id_differs():
    backend = _make_ai_business_client_with_business_id_only()
    config = asyncio.run(backend.fetch_agent_config("45"))

    assert config.agent_id == "45"
    assert config.business_name == "Urban Glow Salon"

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_uses_cached_real_business_when_backend_temporarily_fails():
    backend = _make_ai_business_client_with_transient_business_failure()

    first = asyncio.run(backend.fetch_agent_config("1"))
    second = asyncio.run(backend.fetch_agent_config("1"))

    assert first.business_name == "Urban Glow Salon"
    assert second.business_name == "Urban Glow Salon"
    assert second.agent_id == "1"

    asyncio.run(backend.client.aclose())


def test_fetch_catalog_voice_map_parses_nested_voice_payload():
    nested_voice_payload = [
        {
            "id": 77,
            "agent": 1,
            "business": 1,
            "voice": {
                "id": 14,
                "provider": "elevenlabs",
                "elevenlabs_voice_id": "voice-nested-123",
                "language": "es",
            },
            "is_active": True,
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=nested_voice_payload)
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/business/businesses/",
        api_key="legacy-api-key",
        local_test_mode=False,
    )

    voice_map = asyncio.run(backend._fetch_catalog_voice_map("1", {"id": 1}))

    assert voice_map["es"] == "voice-nested-123"

    asyncio.run(backend.client.aclose())


def test_fetch_agent_ui_context_from_business_catalog():
    backend = _make_client()
    payload = asyncio.run(backend.fetch_agent_ui_context("1"))

    assert payload["business_name"] == "Urban Glow Salon"
    assert payload["services"][0]["name"] == "Special haircut"
    assert "Thu:" in payload["business_hours"]
    assert payload["payment_policy"].startswith("We accept all major credit cards")
    assert payload["supported_languages"] == ["en", "es"]
    assert payload["default_greeting_language"] == "es"
    assert payload["selected_voice_id"] == 14
    assert payload["selected_language_id"] == 14
    assert payload["intake_questions"][0]["answer_type"] == "yes_no"

    asyncio.run(backend.client.aclose())


def test_fetch_intake_question_configs_from_business_catalog_agent_routes():
    backend = _make_client()

    questions = asyncio.run(backend.fetch_intake_question_configs("1"))

    assert questions[0]["question"].startswith("Are you currently pregnant")
    assert questions[0]["when_to_ask"] == "tagged_services"

    asyncio.run(backend.client.aclose())


def test_runtime_phone_binding_resolves_agent_for_inbound():
    backend = _make_client()
    backend.bind_phone_number(agent_id="1", phone_number="+15145550101", phone_number_sid="PN123")

    resolved = asyncio.run(backend.resolve_agent_id_for_inbound("+15145550101"))

    assert resolved == "1"
    asyncio.run(backend.client.aclose())


def test_runtime_forwarding_overrides_agent_config():
    backend = _make_client()
    backend.set_call_forwarding(agent_id="1", forwarding_number="+97317000088")

    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.fallback_phone == "+97317000088"
    asyncio.run(backend.client.aclose())


def test_mongo_like_routing_store_persists_assignment_across_client_instances():
    store = _FakeRoutingStore()
    backend_a = _make_client()
    backend_a.routing_store = store
    backend_a.bind_phone_number(agent_id="1", phone_number="+15145550109", phone_number_sid="PN999")

    backend_b = _make_client()
    backend_b.routing_store = store

    resolved = asyncio.run(backend_b.resolve_agent_id_for_inbound("+15145550109"))
    assignment = backend_b.get_phone_assignment("1")

    assert resolved == "1"
    assert assignment is not None
    assert assignment["phone_number"] == "+15145550109"
    assert assignment["phone_number_sid"] == "PN999"

    asyncio.run(backend_a.client.aclose())
    asyncio.run(backend_b.client.aclose())


def test_build_business_query_answer_focuses_on_specific_service():
    backend = _make_client()
    config = asyncio.run(backend.fetch_agent_config("1"))

    result = backend.build_business_query_answer(config, "Tell me about the special haircut service in detail")

    assert "Special haircut" in result["answer"]
    assert result["matched_services"] == ["Special haircut"]
    assert "Urban Glow Salon offers" not in result["answer"]

    asyncio.run(backend.client.aclose())


def test_build_business_query_answer_avoids_irrelevant_faq_leakage_for_payment_questions():
    backend = _make_client()
    config = asyncio.run(backend.fetch_agent_config("1"))
    config = config.model_copy(
        update={
            "payment_policy": "",
            "deposit_policy": "A 30% deposit is required for bookings over 2 hours.",
            "cancellation_policy": (
                "Please provide 24-hour notice for cancellations. "
                "Digital payments are accepted and refunds are processed within 3 business days."
            ),
            "faqs": {
                "Do you have vegetarian options?": "Yes, we offer vegetarian dishes.",
                "Do you offer delivery or takeaway?": "Yes, takeaway is available.",
            },
        }
    )

    result = backend.build_business_query_answer(config, "Do you accept digital payments and how do refunds work?")

    assert "digital payments" in result["answer"].lower()
    assert "refund" in result["answer"].lower()
    assert "vegetarian" not in result["answer"].lower()
    assert "takeaway" not in result["answer"].lower()

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_blocks_expired_trial_without_overage():
    payload = dict(BUSINESS_PAYLOAD[0])
    payload["subscription"] = {
        "subscription": {
            "active": False,
            "status": "inactive",
            "is_trial": True,
            "trial_end": "2026-04-01T00:00:00Z",
            "allow_overage": False,
        },
        "features_and_usage": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.subscription_policy.access_granted is False
    assert config.subscription_policy.denial_reason == "Trial expired."

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_allows_overage_when_subscription_expired():
    payload = dict(BUSINESS_PAYLOAD[0])
    payload["subscription"] = {
        "subscription": {
            "active": False,
            "status": "inactive",
            "is_trial": False,
            "current_period_end": "2026-04-01T00:00:00Z",
            "allow_overage": True,
        },
        "features_and_usage": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.subscription_policy.access_granted is True
    assert config.subscription_policy.status == "overage"

    asyncio.run(backend.client.aclose())


def test_fetch_agent_config_allows_calls_when_subscription_payload_is_unavailable_string():
    payload = dict(BUSINESS_PAYLOAD[0])
    payload["subscription"] = "No subscription data available"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )
    config = asyncio.run(backend.fetch_agent_config("1"))

    assert config.subscription_policy.access_granted is True
    assert config.subscription_policy.status == "unknown"

    asyncio.run(backend.client.aclose())


def test_google_calendar_booking_flow_supports_create_track_modify_cancel():
    backend = _make_google_booking_client()

    created = asyncio.run(
        backend.book_service(
            "1",
            {
                "service_type": "Special haircut",
                "location": "Dhaka",
                "preferred_date": "15 April 2026",
                "preferred_time": "9:30 PM",
                "customer_name": "Mr. Copper",
                "customer_phone": "01756552585",
            },
        )
    )
    assert created["status"] == "confirmed"
    assert created["external_booking_id"] == "evt_123"
    assert created["booking_ref"].startswith("GCAL-")

    tracked = asyncio.run(backend.track_booking(created["booking_ref"], agent_id="1"))
    assert tracked["status"] == "confirmed"
    assert tracked["external_booking_id"] == "evt_123"

    updated = asyncio.run(
        backend.modify_booking(
            booking_id=created["booking_ref"],
            agent_id="1",
            preferred_time="8:30 PM",
            location="Gulshan, Dhaka",
            notes="Customer requested an earlier slot.",
        )
    )
    assert updated["status"] == "updated"
    assert updated["location"] == "Gulshan, Dhaka"

    cancelled = asyncio.run(backend.cancel_booking(booking_id=created["booking_ref"], agent_id="1"))
    assert cancelled["status"] == "cancelled"
    assert cancelled["external_booking_id"] == "evt_123"

    asyncio.run(backend.client.aclose())


def test_google_calendar_booking_failure_does_not_fall_back_to_synthetic_local_booking():
    google_payload = dict(BUSINESS_PAYLOAD[0])
    google_payload["integrations"] = [
        {
            "provider": "google_calendar",
            "label": "Google Calendar",
            "is_connected": True,
            "access_token": "google-access-token",
            "refresh_token": "google-refresh-token",
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://example.test/api/business/ai-business/?agent_id=1":
            return httpx.Response(200, json={"success": True, "data": google_payload})
        if url == "http://example.test/api/agent/intake-questions/":
            return httpx.Response(200, json=INTAKE_PAYLOAD)
        if url == "http://example.test/api/agent/languages/":
            return httpx.Response(200, json=LANGUAGE_PAYLOAD)
        if url == "http://example.test/api/agent/agent-voices/":
            return httpx.Response(200, json=VOICE_PAYLOAD)
        if url == "http://example.test/api/agent/agents/":
            return httpx.Response(200, json=AGENTS_PAYLOAD)
        if url == "https://www.googleapis.com/calendar/v3/calendars/primary/events" and request.method == "POST":
            return httpx.Response(401, json={"error": {"message": "Invalid Credentials"}})
        if url == "https://oauth2.googleapis.com/token" and request.method == "POST":
            return httpx.Response(401, json={"error": "invalid_grant"})
        raise AssertionError(f"Unexpected URL: {url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
        google_client_id="client-id",
        google_client_secret="client-secret",
    )

    result = asyncio.run(
        backend.book_service(
            "1",
            {
                "service_type": "Special haircut",
                "location": "Dhaka",
                "preferred_date": "15 April 2026",
                "preferred_time": "9:30 PM",
                "customer_name": "Mr. Copper",
                "customer_phone": "01756552585",
            },
        )
    )

    assert result["status"] == "error"
    assert result["provider"] == "google_calendar"
    assert "couldn't finalize your booking" in result["message"].lower()
    assert "booking_ref" not in result or not result["booking_ref"]

    asyncio.run(backend.client.aclose())


def test_calendly_booking_flow_supports_create_track_cancel_and_reschedule_hint():
    backend = _make_calendly_booking_client()

    created = asyncio.run(
        backend.book_service(
            "1",
            {
                "service_type": "Late Night Group Booking",
                "location": "Dhaka, Bangladesh",
                "preferred_date": "28 April 2026",
                "preferred_time": "9:30 PM",
                "customer_name": "Mr. Copper",
                "customer_phone": "01756552585",
            },
        )
    )
    assert created["provider"] == "calendly"
    assert created["status"] == "confirmed"
    assert created["booking_ref"].startswith("CLDY-")
    assert created["external_booking_id"] == "event-123"
    assert created["cancel_url"] == "https://calendly.com/cancellations/test"

    tracked = asyncio.run(backend.track_booking(created["booking_ref"], agent_id="1"))
    assert tracked["provider"] == "calendly"
    assert tracked["status"] == "confirmed"
    assert tracked["external_booking_id"] == "event-123"

    modified = asyncio.run(
        backend.modify_booking(
            booking_id=created["booking_ref"],
            agent_id="1",
            preferred_time="8:30 PM",
        )
    )
    assert modified["status"] == "unsupported"
    assert modified["provider"] == "calendly"
    assert modified["reschedule_url"] == "https://calendly.com/reschedulings/test"

    cancelled = asyncio.run(backend.cancel_booking(booking_id=created["booking_ref"], agent_id="1"))
    assert cancelled["status"] == "cancelled"
    assert cancelled["provider"] == "calendly"
    assert cancelled["external_booking_id"] == "event-123"

    asyncio.run(backend.client.aclose())


def test_resolve_agent_id_for_inbound_uses_default_without_hitting_ai_business_route():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Should not request backend for inbound resolution: {request.url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )

    resolved = asyncio.run(backend.resolve_agent_id_for_inbound("+19999999999"))

    assert resolved == "default"

    asyncio.run(backend.client.aclose())


def test_post_call_report_retries_with_service_jwt_after_forbidden():
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.headers.get("Authorization", ""), str(request.url)))
        if str(request.url) == "http://example.test/api/calls/call-info/" and len(calls) == 1:
            return httpx.Response(403, json={"detail": "Forbidden"})
        if str(request.url) == "http://example.test/api/calls/call-info/" and len(calls) == 2:
            assert request.headers.get("Authorization", "").startswith("Bearer ")
            return httpx.Response(200, json={"status": "completed", "detail": "ok"})
        raise AssertionError(f"Unexpected URL: {request.url}")

    backend = BackendClient(
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://example.test/api/",
        api_key="legacy-api-key",
        local_test_mode=False,
        ai_service_jwt_secret="test-secret",
        ai_service_issuer="ai-service",
    )

    response = asyncio.run(backend.post_call_report({"call_id": "call-1", "call_analytics": {"call_id": "call-1", "outcome": "completed"}}))

    assert response["status"] == "completed"
    assert len(calls) == 2

    asyncio.run(backend.client.aclose())


def test_google_workspace_parses_partial_dates_and_weekdays():
    assert GoogleWorkspaceService._parse_date("28th April") is not None
    assert GoogleWorkspaceService._parse_date("Thursday") is not None


def test_google_workspace_parse_schedule_respects_timezone_date():
    parsed = GoogleWorkspaceService._parse_schedule("1st May 2026", "7:30 p.m.", "Asia/Dhaka")

    assert parsed is not None
    assert parsed.year == 2026
    assert parsed.month == 5
    assert parsed.day == 1
    assert parsed.hour == 19
    assert parsed.minute == 30
    assert parsed.utcoffset() == timedelta(hours=6)


def test_calendly_parse_schedule_uses_timezone_aware_google_logic():
    parsed = CalendlyService._parse_schedule("1st May 2026", "7:30 p.m.", "Asia/Dhaka")

    assert parsed is not None
    assert parsed.year == 2026
    assert parsed.month == 5
    assert parsed.day == 1
    assert parsed.hour == 19
    assert parsed.minute == 30
    assert parsed.utcoffset() == timedelta(hours=6)
