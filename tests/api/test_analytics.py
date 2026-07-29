import time

from src.core.services.call_store import CallStore


def _make_store_with_calls() -> CallStore:
    """Shared fixture: one completed call, one active call."""
    store = CallStore()
    now = time.time()

    rec = store.start_call("call-A", agent_id="ag-1", caller_number="+1000", is_test=False)
    rec.started_at = now - 90
    store.end_call(
        "call-A",
        outcome="completed",
        turn_count=3,
        transcript=[{"role": "user", "content": "book cleaning"}, {"role": "assistant", "content": "Sure"}],
        report_payload={},
    )

    # Active (not ended) call — should appear in list but with 0 duration
    store.start_call("call-B", agent_id="ag-1", caller_number="+2000", is_test=False)
    return store


class _FakeSettings:
    dashboard_revenue_this_month = 71480.0
    twilio_cost_per_minute = 0.05
    openai_input_cost_per_1m_tokens = 5.0
    openai_output_cost_per_1m_tokens = 15.0
    elevenlabs_cost_per_1k_chars = 0.3
    twilio_account_sid = "AC123"
    twilio_auth_token = "auth"
    twilio_phone_number = "+15070000000"
    twilio_websocket_url = ""
    openai_api_key = "sk-live-openai"
    elevenlabs_api_key = "sk-live-eleven"


class _FakeEngine:
    def get_recent_runtime_metrics(self):
        return {
            "avg_response_latency_seconds": 1.4,
            "api_error_rate_percent": 0.3,
        }


class _HealthyRoutingStore:
    def ping(self) -> bool:
        return True


def test_system_health_dashboard_route(client, monkeypatch):
    from src.api.routers import analytics

    monkeypatch.setattr(analytics, "get_settings", lambda: _FakeSettings())

    store = CallStore()
    now = time.time()

    success = store.start_call("call-success", agent_id="31", caller_number="+8801000", is_test=False)
    success.started_at = now - 120
    store.end_call(
        "call-success",
        outcome="completed",
        turn_count=4,
        transcript=[
            {"role": "user", "content": "I want to make a reservation"},
            {"role": "assistant", "content": "Sure, I can help with that."},
        ],
        report_payload={
            "transcript": [
                {"role": "user", "content": "I want to make a reservation"},
                {"role": "assistant", "content": "Sure, I can help with that."},
            ]
        },
    )

    failed = store.start_call("call-failed", agent_id="31", caller_number="+8801001", is_test=False)
    failed.started_at = now - 600
    store.end_call(
        "call-failed",
        outcome="timeout",
        turn_count=2,
        transcript=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "I did not catch that."},
        ],
        report_payload={
            "transcript": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "I did not catch that."},
            ]
        },
    )

    transferred = store.start_call("call-transfer", agent_id="31", caller_number="+8801002", is_test=False)
    transferred.started_at = now - 2400
    store.end_call(
        "call-transfer",
        outcome="transferred",
        turn_count=3,
        transcript=[
            {"role": "user", "content": "I need a human"},
            {"role": "assistant", "content": "I will transfer you now."},
        ],
        report_payload={
            "transcript": [
                {"role": "user", "content": "I need a human"},
                {"role": "assistant", "content": "I will transfer you now."},
            ]
        },
    )

    client.app.state.call_store = store
    client.app.state.conversation_engine = _FakeEngine()
    client.app.state.routing_store = _HealthyRoutingStore()

    response = client.get("/api/v1/analytics/system-health")

    assert response.status_code == 200
    body = response.json()
    assert body["system_health"]["ai_response_latency_seconds"] == 1.4
    assert body["system_health"]["call_success_rate_percent"] == 66.7
    assert body["system_health"]["failed_calls_last_24h"] == 1
    assert body["system_health"]["api_error_rate_percent"] == 0.3
    assert body["system_health"]["twilio"]["status"] == "operational"
    assert body["system_health"]["openai"]["status"] == "operational"
    assert body["system_health"]["elevenlabs"]["status"] == "operational"
    assert body["system_health"]["database"]["status"] == "healthy"
    assert body["profitability"]["revenue_this_month"] == 71480.0
    assert body["profitability"]["estimated_ai_costs_total"] > 0
    assert body["profitability"]["cost_breakdown"]["twilio"] > 0
    assert body["profitability"]["cost_breakdown"]["openai"] > 0
    assert body["profitability"]["cost_breakdown"]["elevenlabs"] > 0
    assert body["profitability"]["gross_profit"] < 71480.0


def test_dashboard_summary_returns_counts(client):
    store = _make_store_with_calls()
    client.app.state.call_store = store

    response = client.get("/api/v1/analytics/summary")

    assert response.status_code == 200
    body = response.json()
    assert body["total_calls"] >= 1
    assert body["calls_today"] >= 1
    assert "avg_duration_seconds" in body
    assert "avg_duration_formatted" in body
    assert "pending_actions" in body


def test_call_list_returns_recent_calls(client):
    store = _make_store_with_calls()
    client.app.state.call_store = store

    response = client.get("/api/v1/analytics/calls")

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    ids = [item["call_id"] for item in body]
    assert "call-A" in ids
    assert all("caller_number" in item for item in body)
    assert all("outcome" in item for item in body)


def test_call_list_respects_limit_param(client):
    store = _make_store_with_calls()
    client.app.state.call_store = store

    response = client.get("/api/v1/analytics/calls", params={"limit": 1})

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_call_detail_returns_transcript(client):
    store = _make_store_with_calls()
    client.app.state.call_store = store

    response = client.get("/api/v1/analytics/call/call-A")

    assert response.status_code == 200
    body = response.json()
    assert body["call_id"] == "call-A"
    assert body["outcome"] == "completed"
    assert body["turn_count"] == 3
    assert body["caller_number"] == "+1000"
    assert any(t["role"] == "user" for t in body["transcript"])


def test_call_detail_returns_not_found_for_missing_call(client):
    store = CallStore()
    client.app.state.call_store = store

    response = client.get("/api/v1/analytics/call/no-such-call")

    assert response.status_code == 200
    body = response.json()
    assert body["call_id"] == "no-such-call"
    assert body["outcome"] == "not_found"
