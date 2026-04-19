"""Analytics API for dashboard metrics, system health, and activity feed."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from src.config import get_settings
from src.core.conversation.engine import ConversationEngine
from src.core.services.call_store import CallStore
from src.core.services.twilio_client import TwilioClient

router = APIRouter(prefix="/analytics", tags=["analytics"])


def _get_call_store(request: Request) -> CallStore:
    store = getattr(request.app.state, "call_store", None)
    if store is None:
        store = CallStore()
        request.app.state.call_store = store
    return store


def _get_conversation_engine(request: Request) -> ConversationEngine | None:
    return getattr(request.app.state, "conversation_engine", None)


class ProviderHealthCard(BaseModel):
    status: str
    detail: str


class SystemHealthSection(BaseModel):
    ai_response_latency_seconds: float = 0.0
    call_success_rate_percent: float = 0.0
    failed_calls_last_24h: int = 0
    api_error_rate_percent: float = 0.0
    twilio: ProviderHealthCard
    openai: ProviderHealthCard
    elevenlabs: ProviderHealthCard
    database: ProviderHealthCard


class CostBreakdown(BaseModel):
    twilio: float = 0.0
    openai: float = 0.0
    elevenlabs: float = 0.0


class ProfitabilitySection(BaseModel):
    revenue_this_month: float = 0.0
    estimated_ai_costs_total: float = 0.0
    cost_breakdown: CostBreakdown
    gross_profit: float = 0.0
    gross_margin_percent: float = 0.0


class SystemHealthDashboardResponse(BaseModel):
    system_health: SystemHealthSection
    profitability: ProfitabilitySection


class DashboardSummary(BaseModel):
    calls_today: int = 0
    calls_this_week: int = 0
    total_calls: int = 0
    avg_duration_seconds: float = 0.0
    avg_duration_formatted: str = "0:00"
    pending_actions: int = 0


class CallListItem(BaseModel):
    call_id: str
    caller_number: str = ""
    duration_seconds: float = 0.0
    turn_count: int = 0
    outcome: str = "unknown"
    is_test: bool = False
    transcript_preview: str = ""
    time_ago: str = ""


class CallDetail(BaseModel):
    call_id: str
    agent_id: str = ""
    caller_number: str = ""
    duration_seconds: float = 0.0
    turn_count: int = 0
    outcome: str = "unknown"
    is_test: bool = False
    transcript: list[dict[str, str]] = Field(default_factory=list)
    summary: str = ""


@router.get("/system-health", response_model=SystemHealthDashboardResponse)
async def get_system_health_dashboard(
    request: Request,
    agent_id: str | None = None,
    store: CallStore = Depends(_get_call_store),
) -> SystemHealthDashboardResponse:
    settings = get_settings()
    engine = _get_conversation_engine(request)
    runtime_metrics = engine.get_recent_runtime_metrics() if engine else {
        "avg_response_latency_seconds": 0.0,
        "api_error_rate_percent": 0.0,
    }

    all_calls = store.get_calls(agent_id=agent_id, limit=5000, include_test=True)
    now = time.time()
    last_24h_cutoff = now - 86400
    month_start = _month_start_timestamp(now)

    completed_calls = [record for record in all_calls if record.ended_at]
    successful_calls = [record for record in completed_calls if record.outcome in {"completed", "transferred"}]
    calls_last_24h = [record for record in completed_calls if (record.ended_at or 0.0) >= last_24h_cutoff]
    failed_calls_last_24h = [record for record in calls_last_24h if record.outcome not in {"completed", "transferred"}]
    current_month_calls = [record for record in completed_calls if record.started_at >= month_start]

    success_rate = 0.0
    if completed_calls:
        success_rate = (len(successful_calls) / len(completed_calls)) * 100.0

    twilio_health = _build_twilio_health_card(settings)
    openai_health = _build_openai_health_card(settings)
    elevenlabs_health = _build_elevenlabs_health_card(settings, runtime_metrics["avg_response_latency_seconds"])
    database_health = _build_database_health_card(request)

    twilio_cost = _estimate_twilio_cost(current_month_calls, settings.twilio_cost_per_minute)
    openai_cost = _estimate_openai_cost(
        current_month_calls,
        input_cost_per_1m_tokens=settings.openai_input_cost_per_1m_tokens,
        output_cost_per_1m_tokens=settings.openai_output_cost_per_1m_tokens,
    )
    elevenlabs_cost = _estimate_elevenlabs_cost(current_month_calls, settings.elevenlabs_cost_per_1k_chars)
    total_cost = twilio_cost + openai_cost + elevenlabs_cost
    gross_profit = settings.dashboard_revenue_this_month - total_cost
    gross_margin = 0.0
    if settings.dashboard_revenue_this_month > 0:
        gross_margin = (gross_profit / settings.dashboard_revenue_this_month) * 100.0

    return SystemHealthDashboardResponse(
        system_health=SystemHealthSection(
            ai_response_latency_seconds=round(runtime_metrics["avg_response_latency_seconds"], 2),
            call_success_rate_percent=round(success_rate, 1),
            failed_calls_last_24h=len(failed_calls_last_24h),
            api_error_rate_percent=round(runtime_metrics["api_error_rate_percent"], 2),
            twilio=twilio_health,
            openai=openai_health,
            elevenlabs=elevenlabs_health,
            database=database_health,
        ),
        profitability=ProfitabilitySection(
            revenue_this_month=round(settings.dashboard_revenue_this_month, 2),
            estimated_ai_costs_total=round(total_cost, 2),
            cost_breakdown=CostBreakdown(
                twilio=round(twilio_cost, 2),
                openai=round(openai_cost, 2),
                elevenlabs=round(elevenlabs_cost, 2),
            ),
            gross_profit=round(gross_profit, 2),
            gross_margin_percent=round(gross_margin, 1),
        ),
    )


@router.get("/summary", response_model=DashboardSummary)
async def get_dashboard_summary(
    agent_id: str | None = None,
    store: CallStore = Depends(_get_call_store),
) -> DashboardSummary:
    """Dashboard metrics: calls today, this week, avg duration."""
    data = store.get_summary(agent_id=agent_id)
    return DashboardSummary(**data)


@router.get("/calls", response_model=list[CallListItem])
async def get_call_list(
    agent_id: str | None = None,
    limit: int = 20,
    store: CallStore = Depends(_get_call_store),
) -> list[CallListItem]:
    """Activity feed - recent call list."""
    records = store.get_calls(agent_id=agent_id, limit=limit)
    return [
        CallListItem(
            call_id=r.call_id,
            caller_number=r.caller_number,
            duration_seconds=r.duration_seconds,
            turn_count=r.turn_count,
            outcome=r.outcome,
            is_test=r.is_test,
            transcript_preview=r.transcript_preview,
            time_ago=r.time_ago,
        )
        for r in records
    ]


@router.get("/call/{call_id}", response_model=CallDetail)
async def get_call_detail(
    call_id: str,
    store: CallStore = Depends(_get_call_store),
) -> CallDetail:
    """Full call detail with transcript."""
    record = store.get_call(call_id)
    if not record:
        return CallDetail(call_id=call_id, outcome="not_found")
    return CallDetail(
        call_id=record.call_id,
        agent_id=record.agent_id,
        caller_number=record.caller_number,
        duration_seconds=record.duration_seconds,
        turn_count=record.turn_count,
        outcome=record.outcome,
        is_test=record.is_test,
        transcript=record.transcript,
        summary=record.summary,
    )


def _month_start_timestamp(now_ts: float) -> float:
    current = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    month_start = current.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    return month_start.timestamp()


def _estimate_twilio_cost(records: list, cost_per_minute: float) -> float:
    total_minutes = sum(max(record.duration_seconds, 0.0) / 60.0 for record in records)
    return total_minutes * max(cost_per_minute, 0.0)


def _estimate_openai_cost(
    records: list,
    *,
    input_cost_per_1m_tokens: float,
    output_cost_per_1m_tokens: float,
) -> float:
    input_chars = 0
    output_chars = 0
    user_turns = 0
    assistant_turns = 0
    for record in records:
        transcript = _extract_transcript(record)
        if transcript:
            # Account for hidden system prompt, tool schema, and message framing.
            input_chars += 4800
            output_chars += 400
        for item in transcript:
            content = str(item.get("content") or "")
            role = item.get("role")
            if role == "user":
                input_chars += len(content)
                user_turns += 1
            elif role == "assistant":
                output_chars += len(content)
                assistant_turns += 1

    input_tokens = (input_chars / 4.0) + (user_turns * 75)
    output_tokens = (output_chars / 4.0) + (assistant_turns * 40)
    return (
        (input_tokens / 1_000_000.0) * max(input_cost_per_1m_tokens, 0.0)
        + (output_tokens / 1_000_000.0) * max(output_cost_per_1m_tokens, 0.0)
    )


def _estimate_elevenlabs_cost(records: list, cost_per_1k_chars: float) -> float:
    assistant_chars = 0
    for record in records:
        transcript = _extract_transcript(record)
        for item in transcript:
            if item.get("role") == "assistant":
                assistant_chars += len(str(item.get("content") or ""))
    return (assistant_chars / 1000.0) * max(cost_per_1k_chars, 0.0)


def _extract_transcript(record) -> list[dict]:
    if getattr(record, "report_payload", None):
        payload = record.report_payload or {}
        transcript = payload.get("transcript")
        if isinstance(transcript, list):
            return transcript
    transcript = getattr(record, "transcript", None)
    return transcript if isinstance(transcript, list) else []


def _is_configured(value: str | None, *, disallow_prefixes: tuple[str, ...] = ()) -> bool:
    normalized = (value or "").strip()
    if not normalized:
        return False
    return not any(normalized.startswith(prefix) for prefix in disallow_prefixes)


def _build_twilio_health_card(settings) -> ProviderHealthCard:
    client = TwilioClient(
        account_sid=settings.twilio_account_sid,
        auth_token=settings.twilio_auth_token,
        phone_number=settings.twilio_phone_number,
        websocket_url=settings.twilio_websocket_url,
    )
    if client.credentials_available:
        return ProviderHealthCard(status="operational", detail="All regions")
    return ProviderHealthCard(status="not_configured", detail="Credentials missing")


def _build_openai_health_card(settings) -> ProviderHealthCard:
    if _is_configured(settings.openai_api_key, disallow_prefixes=("dev-",)):
        return ProviderHealthCard(status="operational", detail="Realtime API")
    return ProviderHealthCard(status="not_configured", detail="API key missing")


def _build_elevenlabs_health_card(settings, avg_latency_seconds: float) -> ProviderHealthCard:
    if not _is_configured(settings.elevenlabs_api_key, disallow_prefixes=("dev-",)):
        return ProviderHealthCard(status="not_configured", detail="API key missing")
    if avg_latency_seconds >= 2.5:
        return ProviderHealthCard(status="degraded", detail="High latency")
    return ProviderHealthCard(status="operational", detail="Voice synthesis healthy")


def _build_database_health_card(request: Request) -> ProviderHealthCard:
    routing_store = getattr(request.app.state, "routing_store", None)
    if routing_store is None:
        return ProviderHealthCard(status="healthy", detail="In-memory store")
    if routing_store.ping():
        return ProviderHealthCard(status="healthy", detail="MongoDB active")
    return ProviderHealthCard(status="degraded", detail="MongoDB unavailable")
