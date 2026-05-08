from __future__ import annotations

import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import jwt
from httpx import AsyncClient, HTTPError, HTTPStatusError, TimeoutException
from loguru import logger
from tenacity import before_sleep_log, retry, retry_if_exception, stop_after_attempt, wait_exponential

from src.api.exceptions import BackendCommunicationError
from src.core.types import AgentConfig, ServiceInfo
from src.core.services.calendly import CalendlyService
from src.core.services.google_workspace import GoogleWorkspaceService


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, TimeoutException):
        return True
    if isinstance(exc, HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class BackendClient:
    _runtime_phone_routing: dict[str, str] = {}
    _runtime_agent_numbers: dict[str, dict[str, str]] = {}
    _runtime_forwarding_numbers: dict[str, str] = {}
    _OPTIONAL_AGENT_ROUTE_PATHS = frozenset(
        {
            "/api/agent/intake-questions",
            "/api/agent/languages",
            "/api/agent/agent-voices",
            "/api/agent/agents",
        }
    )
    _OPTIONAL_ROUTE_COOLDOWN_SECONDS = 300

    def __init__(
        self,
        client: AsyncClient,
        base_url: str,
        api_key: str,
        local_test_mode: bool = False,
        routing_store: Any | None = None,
        ai_service_jwt_secret: str | None = None,
        ai_service_issuer: str | None = None,
        google_client_id: str | None = None,
        google_client_secret: str | None = None,
        calendly_client_id: str | None = None,
        calendly_client_secret: str | None = None,
    ):
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.local_test_mode = local_test_mode
        self.routing_store = routing_store
        self.ai_service_jwt_secret = (ai_service_jwt_secret or "").strip()
        self.ai_service_issuer = (ai_service_issuer or "").strip()
        self.google_workspace = GoogleWorkspaceService(
            client=client,
            client_id=google_client_id,
            client_secret=google_client_secret,
        )
        self.calendly = CalendlyService(
            client=client,
            client_id=calendly_client_id,
            client_secret=calendly_client_secret,
        )

        self.failure_count = 0
        self.circuit_open_until: float | None = None

        self._dummy_db_cache: dict[str, Any] | None = None
        self._runtime_bookings: dict[str, dict[str, Any]] = {}
        self._optional_route_cooldowns: dict[str, float] = {}
        self._agent_config_cache: dict[str, AgentConfig] = {}

    @property
    def _headers(self) -> dict[str, str]:
        api_key = (self.api_key or "").strip()
        if not api_key or api_key in {"change-me", "dev-backend-key"}:
            return {}
        return {"Authorization": f"Bearer {api_key}"}

    def _ensure_circuit(self) -> None:
        if self.circuit_open_until and time.monotonic() < self.circuit_open_until:
            raise BackendCommunicationError("Backend circuit is open")
        if self.circuit_open_until and time.monotonic() >= self.circuit_open_until:
            self.failure_count = 0
            self.circuit_open_until = None

    def _record_failure(self) -> None:
        self.failure_count += 1
        if self.failure_count >= 3:
            self.circuit_open_until = time.monotonic() + 30
            logger.warning("Backend circuit opened for 30 seconds")

    def _record_success(self) -> None:
        self.failure_count = 0
        self.circuit_open_until = None

    def _local_fallback_enabled(self) -> bool:
        placeholder_hosts = {
            "api.your-backend.com",
            "example.com",
        }
        return self.local_test_mode or any(host in self.base_url for host in placeholder_hosts)

    def _is_api_root_base(self) -> bool:
        parsed = urlsplit(self.base_url)
        path = (parsed.path or "").rstrip("/")
        return path in {"", "/api"}

    def _is_business_catalog_endpoint(self) -> bool:
        base = self.base_url.lower()
        return "/api/business/businesses" in base or self._is_api_root_base()

    def _business_catalog_url(self) -> str:
        if "/api/business/businesses" in self.base_url.lower():
            return self.base_url if self.base_url.endswith("/") else f"{self.base_url}/"
        return self._agent_route_url("/api/business/businesses/")

    def _ai_business_catalog_url(self) -> str:
        return self._agent_route_url("/api/business/ai-business/")

    def _use_ai_business_route(self) -> bool:
        return bool(self.ai_service_jwt_secret and self.ai_service_issuer)

    def _service_jwt_headers(self) -> dict[str, str]:
        now = int(time.time())
        payload = {
            "iss": self.ai_service_issuer,
            "iat": now,
            "exp": now + 60,
        }
        token = jwt.encode(payload, self.ai_service_jwt_secret, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}

    def _api_root_url(self) -> str:
        parsed = urlsplit(self.base_url)
        path = parsed.path or ""
        if path.rstrip("/") == "/api":
            path = ""
        if "/api/" in path:
            path = path.split("/api/", 1)[0]
        return f"{parsed.scheme}://{parsed.netloc}{path}".rstrip("/")

    def _agent_route_url(self, path: str) -> str:
        return f"{self._api_root_url()}{path}"

    @staticmethod
    def _normalize_url_path(path: str) -> str:
        return (path or "").rstrip("/") or "/"

    def _optional_route_key(self, url: str) -> str | None:
        path = self._normalize_url_path(urlsplit(url).path)
        if path in self._OPTIONAL_AGENT_ROUTE_PATHS:
            return path
        return None

    def _optional_route_in_cooldown(self, route_key: str) -> bool:
        cooldown_until = self._optional_route_cooldowns.get(route_key)
        if cooldown_until is None:
            return False
        if time.monotonic() < cooldown_until:
            return True
        self._optional_route_cooldowns.pop(route_key, None)
        return False

    def _set_optional_route_cooldown(self, route_key: str, *, status_code: int | None) -> None:
        self._optional_route_cooldowns[route_key] = time.monotonic() + self._OPTIONAL_ROUTE_COOLDOWN_SECONDS
        logger.warning(
            "Optional backend route disabled temporarily",
            route=route_key,
            status_code=status_code,
            cooldown_seconds=self._OPTIONAL_ROUTE_COOLDOWN_SECONDS,
        )

    @staticmethod
    def _should_count_failure_for_circuit(exc: HTTPError) -> bool:
        if isinstance(exc, HTTPStatusError) and exc.response is not None:
            status_code = exc.response.status_code
            return status_code == 429 or status_code >= 500
        return True

    async def _get_optional(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any | None:
        route_key = self._optional_route_key(url)
        if route_key and self._optional_route_in_cooldown(route_key):
            logger.info("Skipping optional backend route during cooldown", route=route_key)
            return None

        try:
            return await self._get(url, headers=headers, params=params)
        except HTTPStatusError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if route_key and status_code in {401, 403, 404}:
                self._set_optional_route_cooldown(route_key, status_code=status_code)
                return None
            raise
        except BackendCommunicationError:
            if route_key:
                logger.warning("Skipping optional backend route because circuit is open", route=route_key)
                return None
            raise

    def _apply_runtime_overrides(self, agent: AgentConfig) -> AgentConfig:
        forwarding_number = self._runtime_forwarding_numbers.get(agent.agent_id)
        if forwarding_number:
            agent = agent.model_copy(update={"fallback_phone": forwarding_number})
        assigned_number = self._runtime_agent_numbers.get(agent.agent_id, {}).get("phone_number")
        if assigned_number:
            notes = list(agent.notes)
            binding_note = f"Assigned number: {assigned_number}"
            if binding_note not in notes:
                notes.append(binding_note)
            agent = agent.model_copy(update={"notes": notes})
        return agent

    def bind_phone_number(
        self,
        *,
        agent_id: str,
        phone_number: str,
        phone_number_sid: str = "",
        friendly_name: str = "",
    ) -> dict[str, str]:
        agent_key = str(agent_id)
        previous_assignment = self._runtime_agent_numbers.get(agent_key)
        if previous_assignment and previous_assignment.get("phone_number") and previous_assignment.get("phone_number") != phone_number:
            self._runtime_phone_routing.pop(previous_assignment["phone_number"], None)
        self._runtime_phone_routing[phone_number] = agent_key
        self._runtime_agent_numbers[agent_key] = {
            "phone_number": phone_number,
            "phone_number_sid": phone_number_sid,
            "friendly_name": friendly_name,
        }
        if self.routing_store:
            try:
                stored = self.routing_store.bind_phone_number(
                    agent_id=agent_key,
                    phone_number=phone_number,
                    phone_number_sid=phone_number_sid,
                    friendly_name=friendly_name,
                )
                self._runtime_agent_numbers[agent_key] = {
                    "phone_number": stored.get("phone_number", phone_number),
                    "phone_number_sid": stored.get("phone_number_sid", phone_number_sid),
                    "friendly_name": stored.get("friendly_name", friendly_name),
                }
                self._runtime_phone_routing[self._runtime_agent_numbers[agent_key]["phone_number"]] = agent_key
            except Exception:  # noqa: BLE001
                logger.warning("Failed to persist phone binding to MongoDB; using in-memory routing")

        return self._runtime_agent_numbers[agent_key]

    def set_call_forwarding(self, *, agent_id: str, forwarding_number: str) -> dict[str, str]:
        agent_key = str(agent_id)
        self._runtime_forwarding_numbers[agent_key] = forwarding_number
        if self.routing_store:
            try:
                self.routing_store.set_call_forwarding(agent_id=agent_key, forwarding_number=forwarding_number)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to persist forwarding number to MongoDB; using in-memory routing")

        return {"agent_id": agent_key, "forwarding_number": forwarding_number}

    def get_phone_assignment(self, agent_id: str) -> dict[str, str] | None:
        assignment = self._runtime_agent_numbers.get(str(agent_id))
        if not assignment and self.routing_store:
            try:
                assignment = self.routing_store.get_phone_assignment(str(agent_id))
                if assignment:
                    self._runtime_agent_numbers[str(agent_id)] = {
                        "phone_number": assignment.get("phone_number", ""),
                        "phone_number_sid": assignment.get("phone_number_sid", ""),
                        "friendly_name": assignment.get("friendly_name", ""),
                    }
                    phone_number = assignment.get("phone_number")
                    if phone_number:
                        self._runtime_phone_routing[phone_number] = str(agent_id)
                    if assignment.get("forwarding_number"):
                        self._runtime_forwarding_numbers[str(agent_id)] = assignment["forwarding_number"]
            except Exception:  # noqa: BLE001
                logger.warning("Failed to load phone assignment from MongoDB; using in-memory routing")
        if not assignment:
            return None
        payload = dict(assignment)
        forwarding_number = self._runtime_forwarding_numbers.get(str(agent_id))
        if forwarding_number:
            payload["forwarding_number"] = forwarding_number
        return payload

    def rebind_phone_number(
        self,
        *,
        agent_id: str,
        phone_number: str,
        phone_number_sid: str = "",
        friendly_name: str = "",
    ) -> dict[str, str]:
        agent_key = str(agent_id)
        previous_agent_id = self._runtime_phone_routing.get(phone_number)
        if previous_agent_id and previous_agent_id != agent_key:
            self._runtime_agent_numbers.pop(previous_agent_id, None)
        return self.bind_phone_number(
            agent_id=agent_key,
            phone_number=phone_number,
            phone_number_sid=phone_number_sid,
            friendly_name=friendly_name,
        )

    def release_phone_number(
        self,
        *,
        agent_id: str | None = None,
        phone_number: str | None = None,
        phone_number_sid: str | None = None,
    ) -> dict[str, str] | None:
        target_agent_id = str(agent_id) if agent_id else None
        released_from_store: dict[str, str] | None = None

        if self.routing_store:
            try:
                released_from_store = self.routing_store.release_phone_number(
                    agent_id=target_agent_id,
                    phone_number=phone_number,
                    phone_number_sid=phone_number_sid,
                )
                if released_from_store:
                    target_agent_id = released_from_store.get("agent_id", target_agent_id)
            except Exception:  # noqa: BLE001
                logger.warning("Failed to release phone assignment from MongoDB; using in-memory routing")

        assignment: dict[str, str] | None = None
        if target_agent_id:
            assignment = self._runtime_agent_numbers.pop(target_agent_id, None)
        else:
            for current_agent_id, current_assignment in list(self._runtime_agent_numbers.items()):
                if (
                    (phone_number and current_assignment.get("phone_number") == phone_number)
                    or (phone_number_sid and current_assignment.get("phone_number_sid") == phone_number_sid)
                ):
                    target_agent_id = current_agent_id
                    assignment = self._runtime_agent_numbers.pop(current_agent_id, None)
                    break

        assignment = assignment or released_from_store

        if not assignment or not target_agent_id:
            return None

        assigned_number = assignment.get("phone_number")
        if assigned_number:
            self._runtime_phone_routing.pop(assigned_number, None)

        payload = dict(assignment)
        forwarding_number = self._runtime_forwarding_numbers.get(target_agent_id)
        if forwarding_number:
            payload["forwarding_number"] = forwarding_number
        payload["agent_id"] = target_agent_id
        return payload

    def _default_dummy_db(self) -> dict[str, Any]:
        return {
            "phone_routing": {
                "+97317000000": "default",
                "+97317111111": "premium",
            },
            "agents": {
                "default": {
                    "agent_id": "default",
                    "business_name": "Bahrain HomeCare Group",
                    "greeting": "Hello, this is Bahrain HomeCare Group. How can I help you today?",
                    "language": "en",
                    "multilingual_enabled": True,
                    "supported_languages": ["en", "ar", "hi"],
                    "default_greeting_language": "en",
                    "language_voice_map": {
                        "en": "elevenlabs-en-default",
                        "ar": "elevenlabs-ar-default",
                        "hi": "elevenlabs-hi-default",
                    },
                    "coverage_country": "Bahrain",
                    "coverage_areas": ["Manama", "Riffa", "Muharraq", "Saar", "Seef", "Juffair"],
                    "fallback_phone": "+97317000000",
                    "max_call_duration_minutes": 5,
                    "intake_questions": [
                        {
                            "key": "service_type",
                            "question": "What service do you need today?",
                            "answer_type": "text",
                            "required": True,
                        },
                        {
                            "key": "location",
                            "question": "Which area are you located in?",
                            "answer_type": "text",
                            "required": True,
                        },
                        {
                            "key": "preferred_time",
                            "question": "What time works best for a visit?",
                            "answer_type": "text",
                            "required": True,
                        },
                        {
                            "key": "allergy_sensitive",
                            "question": "Do you have any allergy or chemical sensitivity we should note?",
                            "answer_type": "yes_no",
                            "required": False,
                            "ask_when": "specific_services",
                            "service_tags": ["cleaning", "salon"],
                        },
                    ],
                    "booking_required_fields": ["service_type", "location", "preferred_time"],
                    "service_catalog": [
                        {
                            "service_id": "ac_repair",
                            "name": "AC Repair and Maintenance",
                            "description": "Diagnosis, refrigerant check, filter cleaning, cooling optimization.",
                            "base_price_bhd": "10-35 BHD",
                            "price_note": "Final quote depends on spare parts and compressor condition.",
                            "keywords": ["ac", "air conditioner", "cooling", "hvac", "split unit"],
                        },
                        {
                            "service_id": "deep_cleaning",
                            "name": "Home Deep Cleaning",
                            "description": "Kitchen, bathroom, floors, and optional sanitization package.",
                            "base_price_bhd": "12-45 BHD",
                            "price_note": "Price varies by home size and selected add-ons.",
                            "keywords": ["cleaning", "deep clean", "home cleaning", "sanitize"],
                        },
                        {
                            "service_id": "salon_home",
                            "name": "At-Home Salon",
                            "description": "Haircut, beard trim, and basic grooming at your location.",
                            "base_price_bhd": "8-25 BHD",
                            "price_note": "Premium stylist and late-night slots cost extra.",
                            "keywords": ["salon", "haircut", "beard", "stylist"],
                        },
                        {
                            "service_id": "general_maintenance",
                            "name": "General Maintenance",
                            "description": "Minor electrical, plumbing, and fixture fixes.",
                            "base_price_bhd": "9-30 BHD",
                            "price_note": "Materials are billed separately when needed.",
                            "keywords": ["maintenance", "plumbing", "electric", "repair"],
                        },
                    ],
                    "business_description": "Professional home services for homeowners and rental properties in Bahrain.",
                    "business_hours": "Mon-Sat 9:00 AM to 9:00 PM",
                    "cancellation_policy": "Cancellations within 2 hours may include a small visit fee.",
                    "payment_policy": "Cash, card, and BenefitPay are accepted.",
                    "deposit_policy": "Deposit required only for large jobs above 50 BHD.",
                    "faqs": {
                        "services": "We offer AC repair, deep cleaning, at-home salon, and general maintenance.",
                        "pricing": "Pricing depends on service type, area, urgency, and parts.",
                        "coverage": "We currently serve Bahrain areas only.",
                    },
                    "additional_information": [
                        "Same-day slots are available based on team capacity.",
                        "An operations specialist confirms final quote and timing.",
                    ],
                    "notes": ["Dummy data for local AI route development."],
                }
            },
            "bookings": {
                "BOOK-10001": {
                    "status": "scheduled",
                    "booking_ref": "BOOK-10001",
                    "message": "Your AC technician is scheduled today between 6:00 PM and 7:00 PM.",
                    "service_name": "AC Repair and Maintenance",
                    "location": "Manama",
                    "preferred_time": "6:00 PM",
                }
            },
        }

    def _load_dummy_db(self) -> dict[str, Any]:
        if self._dummy_db_cache is not None:
            return self._dummy_db_cache

        self._dummy_db_cache = self._default_dummy_db()
        return self._dummy_db_cache

    def _cache_agent_config(self, config: AgentConfig, requested_agent_id: str | None = None) -> None:
        snapshot = config.model_copy(deep=True)
        cache_keys = {snapshot.agent_id}
        if requested_agent_id:
            cache_keys.add(str(requested_agent_id))
        for key in {item for item in cache_keys if item}:
            self._agent_config_cache[key] = snapshot

    def _get_cached_agent_config(self, agent_id: str | None) -> AgentConfig | None:
        if not agent_id:
            return None
        cached = self._agent_config_cache.get(str(agent_id))
        if cached is None:
            return None
        return cached.model_copy(deep=True)

    @retry(
        reraise=True,
        retry=retry_if_exception(_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, "WARNING"),
    )
    async def _get(self, url: str, *, headers: dict[str, str] | None = None, params: dict[str, Any] | None = None) -> Any:
        self._ensure_circuit()
        try:
            response = await self.client.get(url, headers=headers or self._headers, params=params, follow_redirects=True)
            response.raise_for_status()
            self._record_success()
            return response.json()
        except HTTPError as exc:
            if self._should_count_failure_for_circuit(exc):
                self._record_failure()
            else:
                self._record_success()
            logger.exception("Backend GET failed", url=url)
            raise

    @retry(
        reraise=True,
        retry=retry_if_exception(_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        before_sleep=before_sleep_log(logger, "WARNING"),
    )
    async def _post(self, url: str, payload: dict[str, Any], *, headers: dict[str, str] | None = None) -> Any:
        self._ensure_circuit()
        request_headers = dict(self._headers)
        if headers:
            request_headers.update(headers)
        try:
            response = await self.client.post(url, headers=request_headers, json=payload, follow_redirects=True)
            response.raise_for_status()
            self._record_success()
            return response.json()
        except HTTPError as exc:
            if self._should_count_failure_for_circuit(exc):
                self._record_failure()
            else:
                self._record_success()
            logger.exception("Backend POST failed", url=url)
            raise

    def _call_info_url(self) -> str:
        return self._agent_route_url("/api/calls/call-info/")

    async def post_call_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = self._call_info_url()
        try:
            response = await self._post(url, payload)
        except HTTPError as exc:
            response_obj = getattr(exc, "response", None)
            if response_obj is not None and response_obj.status_code in {401, 403} and self._use_ai_business_route():
                try:
                    response = await self._post(url, payload, headers=self._service_jwt_headers())
                except HTTPError as service_exc:
                    raise BackendCommunicationError(f"Failed to post call report: {service_exc}") from service_exc
            else:
                raise BackendCommunicationError(f"Failed to post call report: {exc}") from exc
        if not isinstance(response, dict):
            raise BackendCommunicationError("Call report endpoint returned an unexpected response.")
        return response

    @staticmethod
    def _slug(value: str) -> str:
        cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
        return cleaned.strip("_") or "service"

    @staticmethod
    def _day_name(day_index: int) -> str:
        mapping = {
            0: "Mon",
            1: "Tue",
            2: "Wed",
            3: "Thu",
            4: "Fri",
            5: "Sat",
            6: "Sun",
        }
        return mapping.get(day_index, f"Day {day_index}")

    @staticmethod
    def _compact_time(value: str) -> str:
        if not value:
            return ""
        parts = value.split(":")
        if len(parts) >= 2:
            return f"{parts[0]}:{parts[1]}"
        return value

    @staticmethod
    def _parse_datetime(value: Any) -> datetime | None:
        if not value:
            return None
        text = str(value).strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    @staticmethod
    def _parse_float(value: Any) -> float | None:
        if value in (None, ""):
            return None
        try:
            return float(str(value))
        except (TypeError, ValueError):
            return None

    def _normalize_subscription_policy(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_subscription = payload.get("subscription")
        wrapper = raw_subscription if isinstance(raw_subscription, dict) else {}
        subscription = wrapper.get("subscription") if isinstance(wrapper.get("subscription"), dict) else {}
        features = wrapper.get("features_and_usage") if isinstance(wrapper.get("features_and_usage"), list) else []

        # Some backend responses return a plain string like "No subscription data available".
        # In that case we fail open to avoid blocking all calls due to missing billing metadata.
        if not wrapper and not subscription:
            return {
                "active": True,
                "status": "unknown",
                "is_trial": False,
                "allow_overage": False,
                "access_granted": True,
                "expires_at": None,
                "trial_expires_at": None,
                "denial_reason": "",
                "features": [],
            }

        active = bool(subscription.get("active"))
        status = str(subscription.get("status") or ("active" if active else "inactive")).strip().lower() or "inactive"
        is_trial = bool(subscription.get("is_trial"))

        allow_overage = bool(
            subscription.get("allow_overage")
            or (subscription.get("plan") if isinstance(subscription.get("plan"), dict) else {}).get("allow_overage")
            or wrapper.get("allow_overage")
        )

        current_period_end = self._parse_datetime(subscription.get("current_period_end"))
        trial_end = self._parse_datetime(subscription.get("trial_end"))
        created_at = self._parse_datetime(subscription.get("created_at")) or self._parse_datetime(payload.get("created_at"))
        if is_trial and trial_end is None and created_at is not None:
            trial_end = created_at + timedelta(days=7)

        now = datetime.now(UTC)
        access_granted = False
        denial_reason = ""
        expires_at = current_period_end or trial_end

        if active and status == "active":
            if current_period_end is None or current_period_end >= now:
                access_granted = True
            elif allow_overage:
                access_granted = True
                status = "overage"
            else:
                denial_reason = "Subscription expired."
        elif is_trial:
            if trial_end is None or trial_end >= now:
                access_granted = True
                status = "trial"
            elif allow_overage:
                access_granted = True
                status = "overage"
            else:
                denial_reason = "Trial expired."
        elif allow_overage:
            access_granted = True
            status = "overage"
        else:
            denial_reason = "Subscription inactive."

        normalized_features: list[dict[str, Any]] = []
        for item in features:
            if not isinstance(item, dict):
                continue
            feature = item.get("feature") if isinstance(item.get("feature"), dict) else {}
            identifier = str(feature.get("feature_identifier") or feature.get("name") or "").strip()
            if not identifier:
                continue
            normalized_features.append(
                {
                    "feature_identifier": identifier,
                    "enabled": access_granted,
                    "limit": self._parse_float(feature.get("value")),
                    "total_usage": self._parse_float(item.get("total_usage")) or 0.0,
                    "overage_price": self._parse_float(feature.get("overage_price")),
                }
            )

        return {
            "active": active,
            "status": status,
            "is_trial": is_trial,
            "allow_overage": allow_overage,
            "access_granted": access_granted,
            "expires_at": expires_at.isoformat() if expires_at else None,
            "trial_expires_at": trial_end.isoformat() if trial_end else None,
            "denial_reason": denial_reason,
            "features": normalized_features,
        }

    def _default_questions_for_business(self, business_type: str) -> list[dict[str, Any]]:
        is_salon = "salon" in business_type.lower() or "spa" in business_type.lower()
        questions: list[dict[str, Any]] = [
            {
                "key": "service_type",
                "question": "Which service would you like to book today?",
                "answer_type": "text",
                "required": True,
            },
            {
                "key": "location",
                "question": "What area are you located in?",
                "answer_type": "text",
                "required": True,
            },
            {
                "key": "preferred_time",
                "question": "What time works best for your appointment?",
                "answer_type": "text",
                "required": True,
            },
        ]
        if is_salon:
            questions.append(
                {
                    "key": "stylist_preference",
                    "question": "Do you have any stylist or treatment preference?",
                    "answer_type": "text",
                    "required": False,
                }
            )
        return questions

    def _normalize_business_services(self, services: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for service in services:
            name = str(service.get("name") or "Service").strip()
            category = str(service.get("category_name") or "").strip()
            price = str(service.get("price") or "").strip()
            duration = service.get("duration")
            allow_booking = bool(service.get("allow_booking", True))
            description = str(service.get("description") or "").strip()
            price_note = []
            if duration:
                price_note.append(f"Duration: {duration} minutes")
            if not allow_booking:
                price_note.append("Currently inquiry only")
            keywords = [self._slug(name).replace("_", " ")]
            if category:
                keywords.append(category)
            normalized.append(
                {
                    "service_id": str(service.get("id") or self._slug(name)),
                    "name": name,
                    "description": description or f"{name} service",
                    "base_price": price,
                    "base_price_bhd": price,
                    "currency": "",
                    "price_note": ". ".join(price_note),
                    "keywords": keywords,
                }
            )
        return normalized

    def _normalize_business_faqs(self, faqs: list[dict[str, Any]]) -> dict[str, str]:
        normalized: dict[str, str] = {}
        for item in faqs:
            question = str(item.get("question") or "").strip()
            answer = str(item.get("answer") or "").strip()
            if question and answer:
                normalized[question] = answer
        return normalized

    @staticmethod
    def _query_terms(text: str) -> set[str]:
        stopwords = {
            "what", "which", "when", "where", "who", "does", "do", "did", "your", "you",
            "have", "with", "about", "need", "please", "tell", "know", "kind", "actually",
            "can", "could", "would", "the", "and", "for", "are", "is", "any", "more",
            "detail", "details", "general", "policy", "policies", "service", "services",
        }
        return {
            token
            for token in re.findall(r"[a-zA-Z]{3,}", text.lower())
            if token not in stopwords
        }

    @staticmethod
    def _sentences(value: str) -> list[str]:
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\r?\n+", value or "") if part.strip()]

    def _payment_context_snippets(self, agent: AgentConfig, text: str) -> list[str]:
        snippets: list[str] = []
        payment_keywords = {"payment", "payments", "pay", "card", "cash", "digital", "gateway", "refund", "split", "bill"}

        if agent.payment_policy:
            snippets.append(agent.payment_policy)
        for source in [agent.deposit_policy, agent.cancellation_policy]:
            for sentence in self._sentences(source):
                lowered = sentence.lower()
                if any(keyword in lowered for keyword in payment_keywords):
                    snippets.append(sentence)

        for question, answer in agent.faqs.items():
            q_text = f"{question} {answer}".lower()
            if any(keyword in q_text for keyword in payment_keywords):
                snippets.append(answer)

        unique: list[str] = []
        seen: set[str] = set()
        for item in snippets:
            if item and item not in seen:
                unique.append(item)
                seen.add(item)
        return unique[:3]

    def _relevant_faq_answers(self, agent: AgentConfig, query: str) -> list[str]:
        query_terms = self._query_terms(query)
        if not query_terms:
            return []

        matches: list[tuple[int, str]] = []
        for question, answer in agent.faqs.items():
            faq_terms = self._query_terms(question)
            overlap = query_terms.intersection(faq_terms)
            if len(overlap) >= 2:
                matches.append((len(overlap), answer))
                continue
            combined = f"{question} {answer}".lower()
            if any(term in combined for term in query_terms if len(term) >= 5):
                matches.append((1, answer))

        matches.sort(key=lambda item: item[0], reverse=True)
        unique_answers: list[str] = []
        seen: set[str] = set()
        for _, answer in matches:
            if answer not in seen:
                unique_answers.append(answer)
                seen.add(answer)
        return unique_answers[:2]

    def _normalize_business_hours(self, hours: list[dict[str, Any]]) -> str:
        segments: list[str] = []
        for item in sorted(hours, key=lambda row: int(row.get("day", 99))):
            day_name = self._day_name(int(item.get("day", 99)))
            if item.get("is_closed"):
                segments.append(f"{day_name}: Closed")
                continue
            open_time = self._compact_time(str(item.get("open_time") or ""))
            close_time = self._compact_time(str(item.get("close_time") or ""))
            if open_time and close_time:
                segments.append(f"{day_name}: {open_time}-{close_time}")
        return "; ".join(segments)

    def _policy_content(self, policies: list[dict[str, Any]], policy_type: str) -> str:
        for item in policies:
            if str(item.get("policy_type") or "").strip().lower() == policy_type:
                return str(item.get("content") or "").strip()
        return ""

    @staticmethod
    def _sanitize_greeting(business_name: str, greeting: str | None) -> str:
        fallback = f"Hello, thank you for calling {business_name}. How can I help you today?"
        cleaned = str(greeting or "").strip()
        if not cleaned:
            return fallback

        lowered = cleaned.lower()
        business_lower = business_name.lower().strip()
        weak_patterns = (
            "how are you? how can i help you",
            "how are you and how can i help you",
            "how can i help you",
            "how may i help you",
        )
        if any(pattern == lowered for pattern in weak_patterns):
            return fallback
        if business_lower and business_lower not in lowered and not any(
            marker in lowered for marker in ("thank you for calling", "this is", "welcome to")
        ):
            return fallback
        return cleaned

    def _normalize_business_record(self, payload: dict[str, Any]) -> dict[str, Any]:
        business_name = str(payload.get("name") or payload.get("business_name") or "Business").strip()
        business_type = str(payload.get("business_type") or "").strip()
        description = str(payload.get("description") or "").strip()
        address = str(payload.get("address") or "").strip()
        timezone = str(payload.get("timezone") or "").strip()
        agent_payload = payload.get("agent") if isinstance(payload.get("agent"), dict) else {}
        agent_voice = payload.get("agent_voice") if isinstance(payload.get("agent_voice"), dict) else {}
        agent_identifier = (
            agent_payload.get("id")
            or agent_payload.get("agent_id")
            or payload.get("agent_id")
            or payload.get("id")
            or "default"
        )
        services = self._normalize_business_services(payload.get("services") or [])
        faqs = self._normalize_business_faqs(payload.get("faqs") or [])
        additional_info = [
            str(item.get("content") or "").strip()
            for item in payload.get("additional_info") or []
            if str(item.get("content") or "").strip()
        ]
        if address:
            additional_info.insert(0, f"Business address: {address}")
        if timezone:
            additional_info.append(f"Business timezone: {timezone}")
        if payload.get("business_website"):
            additional_info.append(f"Website: {payload['business_website']}")
        if payload.get("business_email"):
            additional_info.append(f"Contact email: {payload['business_email']}")

        supported_languages: list[str] = []
        default_language: str | None = None
        for item in payload.get("languages") or []:
            if isinstance(item, str):
                code = self._normalize_language_code(item)
                if code:
                    supported_languages.append(code)
                continue
            if not isinstance(item, dict):
                continue
            code = self._normalize_language_code(
                item.get("name")
                or item.get("language")
                or item.get("language_code")
                or item.get("code")
            )
            if code:
                supported_languages.append(code)
                if item.get("is_default"):
                    default_language = code
        supported_languages = [code for code in dict.fromkeys(supported_languages) if code]
        if not default_language:
            default_language = supported_languages[0] if supported_languages else "en"
        if not supported_languages:
            supported_languages = [default_language]

        selected_voice_external_id = str(
            agent_voice.get("elevenlabs_voice_id")
            or agent_voice.get("voice_id")
            or ""
        ).strip()
        language_voice_map: dict[str, str] = {}
        if selected_voice_external_id:
            # AI-business payload usually exposes one active voice; apply it to supported languages.
            for code in supported_languages:
                language_voice_map[code] = selected_voice_external_id

        greeting = self._sanitize_greeting(
            business_name,
            agent_payload.get("greeting_message"),
        )
        return {
            "agent_id": str(agent_identifier),
            "business_name": business_name,
            "business_category": business_type,
            "greeting": greeting,
            "subscription_policy": self._normalize_subscription_policy(payload),
            "intake_questions": self._default_questions_for_business(business_type),
            "language": default_language,
            "multilingual_enabled": bool(agent_payload.get("multilingual_enabled", len(supported_languages) > 1)),
            "supported_languages": supported_languages,
            "default_greeting_language": default_language,
            "language_voice_map": language_voice_map,
            "selected_voice_id": agent_voice.get("id"),
            "fallback_phone": None,
            "max_call_duration_minutes": 15,
            "coverage_country": "",
            "coverage_areas": [address] if address else [],
            "excluded_areas": [],
            "service_catalog": services,
            "booking_required_fields": ["service_type", "location", "preferred_time"],
            "faqs": faqs,
            "business_description": description or business_type,
            "business_hours": self._normalize_business_hours(payload.get("hours") or []),
            "cancellation_policy": self._policy_content(payload.get("policies") or [], "cancellation"),
            "payment_policy": self._policy_content(payload.get("policies") or [], "payment"),
            "deposit_policy": self._policy_content(payload.get("policies") or [], "deposit"),
            "additional_information": additional_info,
            "notes": [f"Business type: {business_type}"] if business_type else [],
        }

    @staticmethod
    def _business_payload_matches_agent(payload: dict[str, Any], agent_id: str) -> bool:
        target = str(agent_id).strip()
        if not target:
            return True
        nested_agent = payload.get("agent")
        candidates: set[str] = set()

        for key in ("id", "agent_id", "agent", "owner", "owner_id", "business_id", "business"):
            value = payload.get(key)
            if value in (None, ""):
                continue
            if isinstance(value, (dict, list, tuple, set)):
                continue
            candidates.add(str(value))

        if isinstance(nested_agent, dict):
            for key in ("id", "agent_id", "agent", "owner", "owner_id"):
                value = nested_agent.get(key)
                if value in (None, ""):
                    continue
                if isinstance(value, (dict, list, tuple, set)):
                    continue
                candidates.add(str(value))

        return target in candidates

    def _select_business_payload(self, payload: Any, agent_id: str | None) -> dict[str, Any]:
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict):
                if agent_id is not None and not self._business_payload_matches_agent(data, str(agent_id)):
                    raise BackendCommunicationError(f"No business payload found for agent_id={agent_id}")
                return data
            if isinstance(data, list):
                payload = data
            else:
                if agent_id is not None and not self._business_payload_matches_agent(payload, str(agent_id)):
                    raise BackendCommunicationError(f"No business payload found for agent_id={agent_id}")
                return payload
        if not isinstance(payload, list):
            raise BackendCommunicationError("Unsupported business payload shape")

        if not payload:
            raise BackendCommunicationError("No businesses returned by backend")

        if agent_id is not None:
            for item in payload:
                if isinstance(item, dict) and self._business_payload_matches_agent(item, str(agent_id)):
                    return item
            raise BackendCommunicationError(f"No business payload found for agent_id={agent_id}")

        for item in payload:
            if bool(item.get("is_active", True)):
                return item

        return payload[0]

    async def _fetch_business_catalog_record(self, agent_id: str | None = None) -> dict[str, Any]:
        if self._use_ai_business_route():
            params = {"agent_id": str(agent_id)} if agent_id else None
            payload = await self._get(
                self._ai_business_catalog_url(),
                headers=self._service_jwt_headers(),
                params=params,
            )
        else:
            payload = await self._get(self._business_catalog_url())
        return self._select_business_payload(payload, agent_id)

    @staticmethod
    def _find_connected_integration(
        business_payload: dict[str, Any],
        provider: str,
    ) -> dict[str, Any] | None:
        integrations = business_payload.get("integrations") or []
        if not isinstance(integrations, list):
            return None
        target = provider.strip().lower()
        for item in integrations:
            if not isinstance(item, dict):
                continue
            if str(item.get("provider") or "").strip().lower() != target:
                continue
            if item.get("is_connected"):
                return item
        return None

    @staticmethod
    def _extract_integration_tokens(integration: dict[str, Any] | None) -> tuple[str, str | None]:
        if not integration:
            return "", None
        access_token = str(integration.get("access_token") or "").strip()
        refresh_token = str(integration.get("refresh_token") or "").strip() or None
        return access_token, refresh_token

    @staticmethod
    def _estimate_service_duration_minutes(agent: AgentConfig, service_name: str) -> int:
        for service in agent.service_catalog:
            if service.name == service_name or service.service_id == service_name:
                price_note = service.price_note or ""
                match = re.search(r"Duration:\s*(\d+)\s*minutes?", price_note, flags=re.IGNORECASE)
                if match:
                    return max(int(match.group(1)), 15)
        return 60

    @staticmethod
    def _policy_text_allows_action(policy_text: str, *, deny_patterns: tuple[str, ...]) -> bool:
        lowered = (policy_text or "").strip().lower()
        if not lowered:
            return True
        return not any(pattern in lowered for pattern in deny_patterns)

    def _allows_booking_cancellation(self, agent: AgentConfig) -> bool:
        return self._policy_text_allows_action(
            agent.cancellation_policy,
            deny_patterns=("no cancellation", "cannot cancel", "non-refundable", "not cancellable", "no refund"),
        )

    def _allows_booking_modification(self, agent: AgentConfig) -> bool:
        return self._policy_text_allows_action(
            agent.cancellation_policy,
            deny_patterns=("no changes", "cannot modify", "no modification", "cannot reschedule", "no reschedule"),
        )

    @staticmethod
    def _collection_items(payload: Any, candidate_keys: tuple[str, ...]) -> list[Any]:
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in candidate_keys:
                value = payload.get(key)
                if isinstance(value, list):
                    return value
            return [payload]
        return []

    @staticmethod
    def _normalize_language_code(value: str | None) -> str:
        raw = str(value or "").strip().lower()
        aliases = {
            "english": "en",
            "arabic": "ar",
            "french": "fr",
            "spanish": "es",
            "hindi": "hi",
            "russian": "ru",
            "german": "de",
            "bengali": "bn",
            "bangla": "bn",
        }
        return aliases.get(raw, raw)

    def _matches_business_context(self, item: dict[str, Any], *, agent_id: str | None, business_payload: dict[str, Any]) -> bool:
        targets = {
            str(value)
            for value in (
                agent_id,
                business_payload.get("id"),
                business_payload.get("agent_id"),
                business_payload.get("owner"),
                business_payload.get("owner_id"),
            )
            if value not in (None, "")
        }
        candidate_keys = (
            "agent_id",
            "agent",
            "business_id",
            "business",
            "business_owner",
            "owner",
            "owner_id",
        )
        candidate_values = [str(item.get(key)) for key in candidate_keys if item.get(key) not in (None, "")]
        if not candidate_values:
            return True
        return any(value in targets for value in candidate_values)

    async def _fetch_catalog_intake_question_configs(
        self,
        agent_id: str | None,
        business_payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        url = self._agent_route_url("/api/agent/intake-questions/")
        payload = await self._get_optional(url)
        if payload is None:
            return []
        items = self._collection_items(payload, ("questions", "results", "data", "items"))
        question_items: list[dict[str, Any]] = []

        for raw_item in items:
            if not isinstance(raw_item, dict):
                continue
            if not self._matches_business_context(raw_item, agent_id=agent_id, business_payload=business_payload):
                continue
            if any(key in raw_item for key in ("question", "question_text", "text")):
                question_items.append(dict(raw_item))
                continue
            for nested_key in ("intake_question", "config"):
                nested = raw_item.get(nested_key)
                if isinstance(nested, dict) and any(key in nested for key in ("question", "question_text", "text")):
                    question_items.append(dict(nested))
                    break

        return question_items

    async def _fetch_catalog_language_settings(
        self,
        agent_id: str | None,
        business_payload: dict[str, Any],
    ) -> dict[str, Any]:
        url = self._agent_route_url("/api/agent/languages/")
        payload = await self._get_optional(url)
        if payload is None:
            return {}
        items = self._collection_items(payload, ("languages", "results", "data", "items"))

        supported_languages: list[str] = []
        default_language: str | None = None
        multilingual_enabled = False

        for raw_item in items:
            if isinstance(raw_item, str):
                code = self._normalize_language_code(raw_item)
                if code:
                    supported_languages.append(code)
                    multilingual_enabled = True
                continue

            if not isinstance(raw_item, dict):
                continue
            if not self._matches_business_context(raw_item, agent_id=agent_id, business_payload=business_payload):
                continue

            code = self._normalize_language_code(
                raw_item.get("language_code")
                or raw_item.get("code")
                or raw_item.get("language")
                or raw_item.get("name")
            )
            is_selected = raw_item.get("is_selected", raw_item.get("selected", raw_item.get("enabled", raw_item.get("is_active", True))))
            is_default = raw_item.get("is_default", raw_item.get("default", False))

            if code and is_selected:
                supported_languages.append(code)
                multilingual_enabled = True
            if code and is_default:
                default_language = code

        unique_supported = [code for code in dict.fromkeys(supported_languages) if code]
        return {
            "supported_languages": unique_supported,
            "default_greeting_language": default_language or (unique_supported[0] if unique_supported else None),
            "language": default_language or (unique_supported[0] if unique_supported else None),
            "multilingual_enabled": multilingual_enabled or len(unique_supported) > 1,
        }

    async def _fetch_catalog_voice_map(
        self,
        agent_id: str | None,
        business_payload: dict[str, Any],
    ) -> dict[str, str]:
        url = self._agent_route_url("/api/agent/agent-voices/")
        payload = await self._get_optional(url)
        if payload is None:
            return {}
        items = self._collection_items(payload, ("voices", "results", "data", "items"))
        voice_map: dict[str, str] = {}

        for raw_item in items:
            if not isinstance(raw_item, dict):
                continue
            if not self._matches_business_context(raw_item, agent_id=agent_id, business_payload=business_payload):
                continue

            nested_voice = raw_item.get("voice") if isinstance(raw_item.get("voice"), dict) else {}
            raw_voice_value = raw_item.get("voice")
            voice_id = str(
                raw_item.get("voice_id")
                or raw_item.get("elevenlabs_voice_id")
                or nested_voice.get("voice_id")
                or nested_voice.get("elevenlabs_voice_id")
                or (raw_voice_value if isinstance(raw_voice_value, str) else "")
                or ""
            ).strip()
            if not voice_id:
                continue

            code = self._normalize_language_code(
                raw_item.get("language_code")
                or raw_item.get("code")
                or raw_item.get("language")
                or raw_item.get("name")
                or nested_voice.get("language_code")
                or nested_voice.get("code")
                or nested_voice.get("language")
                or nested_voice.get("name")
            )
            if not code:
                code = "en"
            if raw_item.get("is_selected", raw_item.get("selected", raw_item.get("enabled", raw_item.get("is_active", True)))):
                voice_map[code] = voice_id

        return voice_map

    async def _fetch_catalog_agent_profile(
        self,
        agent_id: str | None,
        business_payload: dict[str, Any],
    ) -> dict[str, Any]:
        url = self._agent_route_url("/api/agent/agents/")
        payload = await self._get_optional(url)
        if payload is None:
            return {}
        items = self._collection_items(payload, ("agents", "results", "data", "items"))

        selected: dict[str, Any] | None = None
        targets = {
            str(value)
            for value in (
                agent_id,
                business_payload.get("id"),
                business_payload.get("agent_id"),
            )
            if value not in (None, "")
        }
        for item in items:
            if not isinstance(item, dict):
                continue
            item_id = item.get("id")
            if item_id is not None and str(item_id) in targets:
                selected = item
                break
        if selected is None and isinstance(payload, dict) and payload.get("id") is not None:
            selected = payload
        if selected is None:
            return {}

        languages = selected.get("language") or []
        supported_languages: list[str] = []
        default_language: str | None = None
        selected_language_id: int | None = None
        for raw_item in languages:
            if not isinstance(raw_item, dict):
                continue
            code = self._normalize_language_code(raw_item.get("language") or raw_item.get("code"))
            if not code:
                continue
            if raw_item.get("is_greeting", True):
                supported_languages.append(code)
            if raw_item.get("is_default"):
                default_language = code
                selected_language_id = raw_item.get("id")

        unique_supported = [code for code in dict.fromkeys(supported_languages) if code]
        if not default_language and unique_supported:
            default_language = unique_supported[0]
        if selected_language_id is None and languages:
            first_language = next((item for item in languages if isinstance(item, dict)), None)
            if isinstance(first_language, dict):
                selected_language_id = first_language.get("id")

        raw_voices = selected.get("voice") or []
        language_voice_map: dict[str, str] = {}
        selected_voice_id: int | None = None
        selected_voice_external_id: str | None = None
        active_voice_items = [item for item in raw_voices if isinstance(item, dict) and item.get("is_active")]
        voice_candidates = active_voice_items or [item for item in raw_voices if isinstance(item, dict)]

        for raw_item in voice_candidates:
            nested_voice = raw_item.get("voice") if isinstance(raw_item.get("voice"), dict) else raw_item
            if not isinstance(nested_voice, dict):
                continue
            code = self._normalize_language_code(nested_voice.get("language")) or default_language or "en"
            external_voice_id = str(nested_voice.get("elevenlabs_voice_id") or nested_voice.get("voice_id") or "").strip()
            if external_voice_id and code and code not in language_voice_map:
                language_voice_map[code] = external_voice_id
            if selected_voice_id is None and nested_voice.get("id") is not None:
                selected_voice_id = nested_voice.get("id")
            if selected_voice_external_id is None and external_voice_id:
                selected_voice_external_id = external_voice_id

        if default_language and default_language not in language_voice_map and selected_voice_external_id:
            language_voice_map[default_language] = selected_voice_external_id
        if not unique_supported and default_language:
            unique_supported = [default_language]

        result: dict[str, Any] = {
            "multilingual_enabled": bool(selected.get("multilingual_enabled", len(unique_supported) > 1)),
        }
        if selected.get("greeting_message"):
            result["greeting"] = self._sanitize_greeting(
                str(business_payload.get("name") or business_payload.get("business_name") or "Business").strip(),
                selected.get("greeting_message"),
            )
        if unique_supported:
            result["supported_languages"] = unique_supported
        if default_language:
            result["default_greeting_language"] = default_language
            result["language"] = default_language
        if language_voice_map:
            result["language_voice_map"] = language_voice_map
        if selected_voice_id is not None:
            result["selected_voice_id"] = selected_voice_id
        if selected_language_id is not None:
            result["selected_language_id"] = selected_language_id
        return result

    async def _enrich_business_catalog_config(
        self,
        normalized: dict[str, Any],
        *,
        agent_id: str | None,
        business_payload: dict[str, Any],
    ) -> dict[str, Any]:
        enriched = dict(normalized)

        try:
            intake_questions = await self._fetch_catalog_intake_question_configs(agent_id, business_payload)
            if intake_questions:
                enriched["intake_questions"] = intake_questions
        except Exception:  # noqa: BLE001
            logger.warning("Failed to fetch external intake questions; using business defaults", agent_id=agent_id)

        try:
            language_settings = await self._fetch_catalog_language_settings(agent_id, business_payload)
            for key, value in language_settings.items():
                if value not in (None, [], {}):
                    enriched[key] = value
        except Exception:  # noqa: BLE001
            logger.warning("Failed to fetch external language settings; using business defaults", agent_id=agent_id)

        try:
            voice_map = await self._fetch_catalog_voice_map(agent_id, business_payload)
            if voice_map:
                enriched["language_voice_map"] = voice_map
        except Exception:  # noqa: BLE001
            logger.warning("Failed to fetch external voice settings; using default ElevenLabs voice", agent_id=agent_id)

        try:
            agent_profile = await self._fetch_catalog_agent_profile(agent_id, business_payload)
            for key, value in agent_profile.items():
                if value not in (None, [], {}):
                    enriched[key] = value
        except Exception:  # noqa: BLE001
            logger.warning("Failed to fetch external agent profile; using existing business defaults", agent_id=agent_id)

        return enriched
    def _fallback_agent_config(self, agent_id: str | None = None) -> AgentConfig:
        db = self._load_dummy_db()
        agents = db.get("agents", {}) if isinstance(db, dict) else {}
        key = agent_id or "default"
        raw = agents.get(key) or agents.get("default") or self._default_dummy_db()["agents"]["default"]
        payload = self._normalize_agent_config(raw)
        return self._apply_runtime_overrides(AgentConfig(**payload))

    def _normalize_agent_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        service_catalog = payload.get("service_catalog") or payload.get("services") or []
        if service_catalog and isinstance(service_catalog, dict):
            service_catalog = [service_catalog]

        intake_questions = payload.get("intake_questions") or payload.get("intakeQuestions") or []
        language_settings = payload.get("language_settings") or {}
        transfer_settings = payload.get("live_transfer") or {}

        return {
            "agent_id": payload.get("id") or payload.get("agent_id") or "default",
            "business_name": payload.get("business_name") or "Local Home Services Bahrain",
            "greeting": self._sanitize_greeting(
                str(payload.get("business_name") or "Local Home Services Bahrain"),
                payload.get("greeting") or payload.get("greeting_message"),
            ),
            "intake_questions": intake_questions,
            "language": payload.get("language") or language_settings.get("default_language") or "en",
            "multilingual_enabled": payload.get("multilingual_enabled", language_settings.get("enabled", True)),
            "supported_languages": payload.get("supported_languages") or language_settings.get("supported_languages") or ["en", "ar"],
            "default_greeting_language": payload.get("default_greeting_language")
            or language_settings.get("default_greeting_language")
            or payload.get("language")
            or "en",
            "language_voice_map": payload.get("language_voice_map") or language_settings.get("language_voice_map") or {},
            "selected_voice_id": payload.get("selected_voice_id"),
            "selected_language_id": payload.get("selected_language_id"),
            "subscription_policy": payload.get("subscription_policy") or {},
            "fallback_phone": payload.get("fallback_phone") or transfer_settings.get("transfer_number"),
            "max_call_duration_minutes": payload.get("max_call_duration_minutes") or transfer_settings.get("max_duration_minutes") or 5,
            "coverage_country": payload.get("coverage_country") or "Bahrain",
            "coverage_areas": payload.get("coverage_areas") or [],
            "excluded_areas": payload.get("excluded_areas") or [],
            "service_catalog": service_catalog,
            "booking_required_fields": payload.get("booking_required_fields") or ["service_type", "location", "preferred_time"],
            "faqs": payload.get("faqs") or {},
            "business_description": payload.get("business_description") or payload.get("description") or "",
            "business_hours": payload.get("business_hours") or "",
            "cancellation_policy": payload.get("cancellation_policy") or "",
            "payment_policy": payload.get("payment_policy") or "",
            "deposit_policy": payload.get("deposit_policy") or "",
            "additional_information": payload.get("additional_information") or [],
            "notes": payload.get("notes") or [],
        }

    def _agent_to_ui_context(self, agent: AgentConfig) -> dict[str, Any]:
        return {
            "agent_id": agent.agent_id,
            "business_name": agent.business_name,
            "business_category": agent.business_category,
            "greeting": agent.greeting,
            "language": agent.language,
            "multilingual_enabled": agent.multilingual_enabled,
            "supported_languages": agent.supported_languages,
            "default_greeting_language": agent.default_greeting_language,
            "selected_voice_id": agent.selected_voice_id,
            "selected_language_id": agent.selected_language_id,
            "fallback_phone": agent.fallback_phone,
            "max_call_duration_minutes": agent.max_call_duration_minutes,
            "coverage_country": agent.coverage_country,
            "coverage_areas": list(agent.coverage_areas),
            "booking_required_fields": list(agent.booking_required_fields),
            "services": [service.model_dump() for service in agent.service_catalog],
            "faqs": dict(agent.faqs),
            "business_description": agent.business_description,
            "business_hours": agent.business_hours,
            "cancellation_policy": agent.cancellation_policy,
            "payment_policy": agent.payment_policy,
            "deposit_policy": agent.deposit_policy,
            "additional_information": list(agent.additional_information),
            "intake_questions": [question.model_dump() for question in agent.intake_questions],
            "notes": list(agent.notes),
        }

    async def fetch_agent_config(self, agent_id: str | None = None) -> AgentConfig:
        if self._local_fallback_enabled():
            return self._fallback_agent_config(agent_id)

        if self._is_business_catalog_endpoint():
            try:
                payload = await self._fetch_business_catalog_record(agent_id)
                normalized = self._normalize_business_record(payload)
                if agent_id:
                    normalized["agent_id"] = str(agent_id)
                normalized = await self._enrich_business_catalog_config(
                    normalized,
                    agent_id=agent_id,
                    business_payload=payload,
                )
                config = self._apply_runtime_overrides(AgentConfig(**normalized))
                self._cache_agent_config(config, requested_agent_id=agent_id)
                return config
            except Exception:  # noqa: BLE001
                cached = self._get_cached_agent_config(agent_id)
                if cached is not None:
                    logger.warning("Using cached agent config after backend fetch failure", agent_id=agent_id)
                    return self._apply_runtime_overrides(cached)
                logger.warning("Falling back to local dummy agent config", agent_id=agent_id)
                return self._fallback_agent_config(agent_id)

        url = f"{self.base_url}/agents/{agent_id or 'default'}/voice-config"
        try:
            payload = await self._get(url)
            normalized = self._normalize_agent_config(payload)
            intake_questions = await self.fetch_intake_question_configs(str(normalized.get("agent_id") or agent_id or "default"))
            if intake_questions:
                normalized["intake_questions"] = intake_questions
            return self._apply_runtime_overrides(AgentConfig(**normalized))
        except Exception:  # noqa: BLE001
            logger.warning("Falling back to local dummy agent config", agent_id=agent_id)
            return self._fallback_agent_config(agent_id)

    async def fetch_intake_questions(self, agent_id: str | None = None) -> list[str]:
        config = await self.fetch_agent_config(agent_id)
        return [item.question for item in config.intake_questions]

    async def fetch_intake_question_configs(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        if not agent_id or self._local_fallback_enabled():
            config = await self.fetch_agent_config(agent_id)
            return [item.model_dump() for item in config.intake_questions]

        if self._is_business_catalog_endpoint():
            try:
                payload = await self._fetch_business_catalog_record(agent_id)
                questions = await self._fetch_catalog_intake_question_configs(agent_id, payload)
                if questions:
                    return questions
            except Exception:  # noqa: BLE001
                logger.warning("Failed to fetch catalog intake questions; using business defaults", agent_id=agent_id)
            normalized = self._normalize_business_record(await self._fetch_business_catalog_record(agent_id))
            return [item.model_dump() for item in AgentConfig(**normalized).intake_questions]

        url = f"{self.base_url}/agents/{agent_id}/intake-questions"
        try:
            payload = await self._get(url)
            questions = payload.get("questions") if isinstance(payload, dict) else payload
            if isinstance(questions, list):
                return [dict(item) if isinstance(item, dict) else {"question": str(item)} for item in questions]
        except Exception:  # noqa: BLE001
            logger.warning("Failed to fetch remote intake questions; falling back to agent config", agent_id=agent_id)
        return [item.model_dump() for item in self._fallback_agent_config(agent_id).intake_questions]

    async def fetch_agent_ui_context(self, agent_id: str | None = None) -> dict[str, Any]:
        if self._local_fallback_enabled():
            agent = self._fallback_agent_config(agent_id)
            return self._agent_to_ui_context(agent)

        if self._is_business_catalog_endpoint():
            try:
                agent = await self.fetch_agent_config(agent_id)
                return self._agent_to_ui_context(agent)
            except Exception:  # noqa: BLE001
                logger.warning("Falling back to local UI context", agent_id=agent_id)
                agent = self._fallback_agent_config(agent_id)
                return self._agent_to_ui_context(agent)

        url = f"{self.base_url}/agents/{agent_id or 'default'}/ui-context"
        try:
            payload = await self._get(url)
            if isinstance(payload, dict):
                return payload
        except Exception:  # noqa: BLE001
            logger.warning("Falling back to local UI context", agent_id=agent_id)

        agent = self._fallback_agent_config(agent_id)
        return self._agent_to_ui_context(agent)

    async def resolve_agent_id_for_inbound(self, to_number: str | None) -> str | None:
        if not to_number:
            return None

        runtime_match = self._runtime_phone_routing.get(to_number)
        if runtime_match:
            return runtime_match

        if self.routing_store:
            try:
                stored_match = self.routing_store.resolve_agent_id_for_inbound(to_number)
                if stored_match:
                    assignment = self.routing_store.get_phone_assignment(stored_match) or {}
                    self._runtime_phone_routing[to_number] = stored_match
                    self._runtime_agent_numbers[stored_match] = {
                        "phone_number": assignment.get("phone_number", to_number),
                        "phone_number_sid": assignment.get("phone_number_sid", ""),
                        "friendly_name": assignment.get("friendly_name", ""),
                    }
                    if assignment.get("forwarding_number"):
                        self._runtime_forwarding_numbers[stored_match] = assignment["forwarding_number"]
                    return stored_match
            except Exception:  # noqa: BLE001
                logger.warning("MongoDB phone routing lookup failed; falling back to in-memory/default resolution")

        if self._local_fallback_enabled():
            db = self._load_dummy_db()
            routing = db.get("phone_routing", {}) if isinstance(db, dict) else {}
            mapped = routing.get(to_number)
            return str(mapped) if mapped else None

        if self._is_business_catalog_endpoint():
            try:
                if self._use_ai_business_route():
                    logger.warning("No number-to-agent mapping found; AI business route requires explicit agent_id, using default mapping")
                    return "default"
                payload = await self._fetch_business_catalog_record()
                value = payload.get("id")
                return str(value) if value is not None else None
            except Exception:  # noqa: BLE001
                logger.warning("Business catalog agent resolution failed; using default mapping")
                return "default"

        url = f"{self.base_url}/telephony/resolve-agent"
        try:
            payload = await self._post(url, {"to_number": to_number})
            value = payload.get("agent_id") if isinstance(payload, dict) else None
            return str(value) if value else None
        except Exception:  # noqa: BLE001
            logger.warning("Agent resolution failed; using default mapping")
            db = self._load_dummy_db()
            routing = db.get("phone_routing", {}) if isinstance(db, dict) else {}
            mapped = routing.get(to_number)
            return str(mapped) if mapped else None

    async def answer_business_query(self, query: str, agent_id: str | None = None) -> dict[str, Any]:
        agent = await self.fetch_agent_config(agent_id)
        return self.build_business_query_answer(agent, query)

    def _find_matching_services(self, query: str, agent: AgentConfig) -> list[ServiceInfo]:
        text = query.lower()
        matches: list[ServiceInfo] = []
        seen_ids: set[str] = set()

        for service in agent.service_catalog:
            candidates = [service.name, service.service_id, *service.keywords]
            if any(candidate and candidate.lower() in text for candidate in candidates):
                if service.service_id not in seen_ids:
                    matches.append(service)
                    seen_ids.add(service.service_id)
                    continue

            query_tokens = set(re.findall(r"[a-zA-Z]{3,}", text))
            service_tokens = {
                token
                for token in re.findall(r"[a-zA-Z]{3,}", " ".join([service.name, service.service_id, *service.keywords]).lower())
            }
            if query_tokens and service_tokens and query_tokens.intersection(service_tokens):
                if service.service_id not in seen_ids:
                    matches.append(service)
                    seen_ids.add(service.service_id)

        return matches

    def build_business_query_answer(self, agent: AgentConfig, query: str) -> dict[str, Any]:
        text = query.lower()
        matched_services = self._find_matching_services(query, agent)

        service_lines: list[str] = []
        services_to_describe = matched_services or agent.service_catalog[:6]
        for service in services_to_describe[:6]:
            price = service.base_price or service.base_price_bhd or "pricing varies"
            description = service.description.strip() or service.name
            line = f"{service.name}: {description} ({price})"
            if service.price_note:
                line += f". {service.price_note}"
            service_lines.append(line)

        snippets: list[str] = []
        service_query_tokens = ["service", "services", "provide", "offer", "detail", "details", "about", "explain"]

        if any(token in text for token in [*service_query_tokens, "business", "company"]):
            if matched_services and service_lines:
                snippets.append(f"For {matched_services[0].name}, {service_lines[0]}")
            elif service_lines:
                featured = [service.name for service in agent.service_catalog[:4]]
                remainder = max(0, len(agent.service_catalog) - len(featured))
                summary = f"{agent.business_name} mainly offers {', '.join(featured)}"
                if remainder:
                    summary += f", and {remainder} more options"
                snippets.append(summary + ".")
            elif agent.business_description:
                snippets.append(agent.business_description)

        if any(token in text for token in ["price", "pricing", "cost", "rate", "quote", "fee"]):
            if service_lines:
                if matched_services:
                    snippets.append(f"Pricing for {matched_services[0].name} starts from {matched_services[0].base_price or matched_services[0].base_price_bhd or 'pricing varies'}.")
                else:
                    snippets.append("Current pricing includes " + "; ".join(service_lines[:3]) + ".")
            else:
                snippets.append("Pricing depends on the selected service and appointment details.")

        if any(token in text for token in ["hour", "open", "close", "timing", "time"]):
            if agent.business_hours:
                snippets.append(f"Our business hours are {agent.business_hours}.")
            else:
                snippets.append("Business hours vary by day, and our team can confirm the latest schedule for you.")

        if any(token in text for token in ["payment", "pay", "deposit", "card", "cash"]):
            payment_snippets = self._payment_context_snippets(agent, text)
            if payment_snippets:
                snippets.extend(payment_snippets)
            else:
                snippets.append("Payment details depend on the selected service, and we can confirm the exact policy for you.")

        if any(token in text for token in ["cancel", "cancellation", "refund", "reschedule"]):
            if agent.cancellation_policy:
                snippets.append(agent.cancellation_policy)
            else:
                snippets.append("Cancellation terms depend on the appointment type, and we can confirm the latest policy for you.")

        if "polic" in text and not any(token in text for token in ["payment", "pay", "deposit", "cancel", "cancellation", "refund"]):
            policy_bits = [agent.cancellation_policy, agent.payment_policy, agent.deposit_policy]
            snippets.extend([bit for bit in policy_bits if bit][:3])

        if any(token in text for token in ["where", "address", "location", "located"]):
            location_added = False
            if agent.coverage_areas:
                snippets.append(f"We are located at or serve {', '.join(agent.coverage_areas[:5])}.")
                location_added = True
            else:
                for info in agent.additional_information:
                    if "address:" in info.lower():
                        snippets.append(info)
                        location_added = True
                        break
            if not location_added:
                snippets.append("We can confirm the exact service area and address details for you.")

        snippets.extend(self._relevant_faq_answers(agent, query))

        if not snippets:
            if agent.business_description:
                snippets.append(agent.business_description)
            elif service_lines:
                snippets.append(f"{agent.business_name} offers {', '.join(service_lines)}.")
            else:
                snippets.append(
                    f"{agent.business_name} can help with bookings, service details, pricing guidance, and booking status updates."
                )

        return {
            "answer": " ".join(snippets[:3]).strip(),
            "suggested_services": [service.name for service in (matched_services or agent.service_catalog[:5])],
            "matched_services": [service.name for service in matched_services],
        }

    def _find_service_in_catalog(self, answer: str, agent: AgentConfig) -> dict[str, Any] | None:
        lowered = (answer or "").lower()
        for service in agent.service_catalog:
            tokens = [service.name, service.service_id, *service.keywords]
            if any(token.lower() in lowered for token in tokens if token):
                return service.model_dump()
        return None

    async def _google_calendar_bundle(
        self,
        agent_id: str,
    ) -> tuple[dict[str, Any], AgentConfig, str, str | None] | None:
        try:
            business_payload = await self._fetch_business_catalog_record(agent_id)
            integration = self._find_connected_integration(business_payload, "google_calendar")
            access_token, refresh_token = self._extract_integration_tokens(integration)
            if not access_token:
                return None
            agent = await self.fetch_agent_config(agent_id)
            return business_payload, agent, access_token, refresh_token
        except Exception:  # noqa: BLE001
            logger.warning("Failed to resolve Google Calendar integration bundle", agent_id=agent_id)
            return None

    async def _calendly_bundle(
        self,
        agent_id: str,
    ) -> tuple[dict[str, Any], AgentConfig, str, str | None] | None:
        try:
            business_payload = await self._fetch_business_catalog_record(agent_id)
            integration = self._find_connected_integration(business_payload, "calendly")
            access_token, refresh_token = self._extract_integration_tokens(integration)
            if not access_token:
                return None
            agent = await self.fetch_agent_config(agent_id)
            return business_payload, agent, access_token, refresh_token
        except Exception:  # noqa: BLE001
            logger.warning("Failed to resolve Calendly integration bundle", agent_id=agent_id)
            return None

    @staticmethod
    def _booking_cache_keys(payload: dict[str, Any]) -> list[str]:
        keys: list[str] = []
        for candidate in (
            payload.get("booking_ref"),
            payload.get("short_booking_id"),
            payload.get("external_booking_id"),
            payload.get("event_uri"),
            payload.get("invitee_uri"),
        ):
            value = str(candidate or "").strip()
            if value:
                keys.append(value)
        return keys

    def _cache_booking_payload(self, payload: dict[str, Any]) -> None:
        for key in self._booking_cache_keys(payload):
            self._runtime_bookings[key] = payload

    async def book_service(self, agent_id: str, answers: dict[str, str]) -> dict[str, Any]:
        google_bundle = await self._google_calendar_bundle(agent_id)
        if google_bundle:
            business_payload, agent, access_token, refresh_token = google_bundle
            service_answer = (
                answers.get("service_type")
                or answers.get("service")
                or answers.get("service_name")
                or answers.get("q0")
                or ""
            )
            location_answer = answers.get("location") or answers.get("q1") or ""
            time_answer = answers.get("preferred_time") or answers.get("q2") or ""
            date_answer = answers.get("preferred_date") or ""
            customer_name = answers.get("customer_name") or ""
            customer_phone = answers.get("customer_phone") or ""

            matched = self._find_service_in_catalog(service_answer, agent)
            if matched:
                notes = "\n".join(
                    f"{key}: {value}"
                    for key, value in answers.items()
                    if key not in {"service_type", "service", "service_name", "location", "preferred_date", "preferred_time", "customer_name", "customer_phone"}
                    and value not in (None, "")
                )
                duration = self._estimate_service_duration_minutes(agent, matched.get("name", service_answer))
                try:
                    result = await self.google_workspace.create_booking_event(
                        access_token=access_token,
                        refresh_token=refresh_token,
                        business_name=agent.business_name,
                        service_name=matched.get("name") or service_answer,
                        customer_name=customer_name,
                        customer_phone=customer_phone,
                        location=location_answer,
                        preferred_date=date_answer,
                        preferred_time=time_answer,
                        timezone=str(business_payload.get("timezone") or "UTC"),
                        duration_minutes=duration,
                        notes=notes,
                        metadata={"agent_id": str(agent_id)},
                    )
                    payload = {
                        **result,
                        "agent_id": agent_id,
                        "location": location_answer,
                        "preferred_date": date_answer,
                        "preferred_time": time_answer,
                        "customer_name": customer_name,
                        "customer_phone": customer_phone,
                        "answers": answers,
                    }
                    self._cache_booking_payload(payload)
                    return payload
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Google Calendar booking failed; not falling back to synthetic local booking", agent_id=agent_id)
                    return {
                        "status": "error",
                        "message": (
                            "I couldn't finalize your booking in the connected calendar right now. "
                            "Please try again shortly or let me connect you to a human agent."
                        ),
                        "provider": "google_calendar",
                        "error_detail": str(exc),
                    }

        calendly_bundle = await self._calendly_bundle(agent_id)
        if calendly_bundle:
            business_payload, agent, access_token, refresh_token = calendly_bundle
            service_answer = (
                answers.get("service_type")
                or answers.get("service")
                or answers.get("service_name")
                or answers.get("q0")
                or ""
            )
            location_answer = answers.get("location") or answers.get("q1") or ""
            time_answer = answers.get("preferred_time") or answers.get("q2") or ""
            date_answer = answers.get("preferred_date") or ""
            customer_name = answers.get("customer_name") or ""
            customer_phone = answers.get("customer_phone") or ""
            customer_email = answers.get("customer_email") or None
            matched = self._find_service_in_catalog(service_answer, agent)
            service_name = matched.get("name") if matched else service_answer
            notes = "\n".join(
                f"{key}: {value}"
                for key, value in answers.items()
                if key not in {"service_type", "service", "service_name", "location", "preferred_date", "preferred_time", "customer_name", "customer_phone", "customer_email"}
                and value not in (None, "")
            )
            try:
                result = await self.calendly.create_booking(
                    access_token=access_token,
                    refresh_token=refresh_token,
                    service_name=service_name,
                    customer_name=customer_name,
                    customer_phone=customer_phone,
                    customer_email=customer_email,
                    preferred_date=date_answer,
                    preferred_time=time_answer,
                    location=location_answer,
                    timezone=str(business_payload.get("timezone") or "UTC"),
                    notes=notes,
                )
                payload = {
                    **result,
                    "agent_id": agent_id,
                    "location": location_answer,
                    "preferred_date": date_answer,
                    "preferred_time": time_answer,
                    "customer_name": customer_name,
                    "customer_phone": customer_phone,
                    "answers": answers,
                }
                self._cache_booking_payload(payload)
                return payload
            except Exception as exc:  # noqa: BLE001
                logger.warning("Calendly booking failed; not falling back to synthetic local booking", agent_id=agent_id)
                return {
                    "status": "error",
                    "message": (
                        "I couldn't finalize your booking in the connected scheduling system right now. "
                        "Please try again shortly or let me connect you to a human agent."
                    ),
                    "provider": "calendly",
                    "error_detail": str(exc),
                }

        if self._local_fallback_enabled():
            return self._book_local(agent_id, answers)

        url = f"{self.base_url}/agents/{agent_id}/bookings"
        try:
            return await self._post(url, {"answers": answers})
        except Exception:  # noqa: BLE001
            logger.warning("Remote booking failed; using local booking fallback", agent_id=agent_id)
            return self._book_local(agent_id, answers)

    def _book_local(self, agent_id: str, answers: dict[str, str]) -> dict[str, Any]:
        agent = self._fallback_agent_config(agent_id)
        service_answer = (
            answers.get("service_type")
            or answers.get("service")
            or answers.get("service_name")
            or answers.get("q0")
            or ""
        )
        location_answer = answers.get("location") or answers.get("q1") or ""
        time_answer = answers.get("preferred_time") or answers.get("q2") or ""
        date_answer = answers.get("preferred_date") or ""

        matched = self._find_service_in_catalog(service_answer, agent)
        booking_ref = f"BOOK-{int(time.time())}"

        if not matched:
            return {
                "status": "unsupported_service",
                "booking_ref": booking_ref,
                "message": (
                    "I can currently book AC repair, deep cleaning, at-home salon, or general maintenance. "
                    "Please tell me which one you need."
                ),
                "answers": answers,
            }

        short_booking_id = re.sub(r"\D", "", booking_ref)[-5:] or re.sub(r"\D", "", booking_ref)

        # Build comprehensive booking record
        payload: dict[str, Any] = {
            "status": "confirmed",
            "booking_ref": booking_ref,
            "short_booking_id": short_booking_id,
            "agent_id": agent_id,
            "service_name": matched.get("name"),
            "service_id": matched.get("service_id"),
            "location": location_answer,
            "preferred_date": date_answer,
            "preferred_time": time_answer,
            "price_range": matched.get("base_price_bhd"),
            "created_at": time.time(),
        }

        # Customer info
        if answers.get("customer_name"):
            payload["customer_name"] = answers["customer_name"]
        if answers.get("customer_phone"):
            payload["customer_phone"] = answers["customer_phone"]

        # Service-specific details
        if answers.get("property_type"):
            payload["property_type"] = answers["property_type"]
        if answers.get("num_rooms"):
            payload["num_rooms"] = answers["num_rooms"]
        if answers.get("specific_areas"):
            payload["specific_areas"] = answers["specific_areas"]
        if answers.get("allergy_info"):
            payload["allergy_info"] = answers["allergy_info"]
        if answers.get("issue_description"):
            payload["issue_description"] = answers["issue_description"]
        if answers.get("urgency"):
            payload["urgency"] = answers["urgency"]
        if answers.get("special_instructions"):
            payload["special_instructions"] = answers["special_instructions"]

        # Build confirmation message
        date_str = f" on {date_answer}" if date_answer else ""
        time_str = f" at {time_answer}" if time_answer else ""
        location_str = f" in {location_answer}" if location_answer else ""

        payload["message"] = (
            f"Booking {booking_ref} is confirmed for {matched.get('name')}"
            f"{location_str}{date_str}{time_str}. "
            f"Your booking reference is {short_booking_id}. "
            f"Our operations team will confirm final timing and quote shortly."
        )
        payload["answers"] = answers

        self._runtime_bookings[booking_ref] = payload
        if short_booking_id:
            self._runtime_bookings[short_booking_id] = payload
        return payload

    async def track_booking(self, booking_id: str, agent_id: str | None = None) -> dict[str, Any]:
        normalized = booking_id.strip().upper()
        if not normalized:
            raise BackendCommunicationError("booking_id is required")

        cached = self._runtime_bookings.get(normalized)
        if cached:
            if agent_id and cached.get("provider") == "google_calendar":
                google_bundle = await self._google_calendar_bundle(agent_id)
                if google_bundle:
                    _, _, access_token, refresh_token = google_bundle
                    try:
                        payload = await self.google_workspace.get_booking_event(
                            access_token=access_token,
                            refresh_token=refresh_token,
                            booking_id=str(cached.get("external_booking_id") or normalized),
                        )
                        if payload:
                            payload.update(
                                {
                                    "provider": "google_calendar",
                                    "booking_ref": cached.get("booking_ref") or payload.get("booking_ref"),
                                    "short_booking_id": cached.get("short_booking_id") or payload.get("short_booking_id"),
                                }
                            )
                            self._cache_booking_payload(payload)
                            return payload
                    except Exception:  # noqa: BLE001
                        logger.warning("Google Calendar track booking failed; using cached payload", booking_id=normalized, agent_id=agent_id)
            if agent_id and cached.get("provider") == "calendly" and cached.get("external_booking_id"):
                calendly_bundle = await self._calendly_bundle(agent_id)
                if calendly_bundle:
                    _, _, access_token, refresh_token = calendly_bundle
                    try:
                        payload = await self.calendly.get_booking(
                            access_token=access_token,
                            refresh_token=refresh_token,
                            event_uuid=str(cached.get("external_booking_id")),
                            booking_ref=str(cached.get("booking_ref") or ""),
                            short_booking_id=str(cached.get("short_booking_id") or ""),
                            invitee_uri=str(cached.get("invitee_uri") or "") or None,
                        )
                        payload.update({"agent_id": agent_id})
                        self._cache_booking_payload(payload)
                        return payload
                    except Exception:  # noqa: BLE001
                        logger.warning("Calendly track booking failed; using cached payload", booking_id=normalized, agent_id=agent_id)
            return cached

        if agent_id:
            google_bundle = await self._google_calendar_bundle(agent_id)
            if google_bundle:
                _, _, access_token, refresh_token = google_bundle
                try:
                    payload = await self.google_workspace.get_booking_event(
                        access_token=access_token,
                        refresh_token=refresh_token,
                        booking_id=normalized,
                    )
                    if payload:
                        return payload
                except Exception:  # noqa: BLE001
                    logger.warning("Google Calendar track booking failed; falling back", booking_id=normalized, agent_id=agent_id)
            calendly_bundle = await self._calendly_bundle(agent_id)
            if calendly_bundle:
                logger.warning("Calendly booking lookup needs a cached booking reference; falling back", booking_id=normalized, agent_id=agent_id)

        if self._local_fallback_enabled():
            return self._track_local(normalized)

        url = f"{self.base_url}/agents/{agent_id or 'default'}/bookings/{normalized}"
        try:
            payload = await self._get(url)
            if isinstance(payload, dict):
                return payload
        except Exception:  # noqa: BLE001
            logger.warning("Remote track booking failed; using local fallback", booking_id=normalized)

        return self._track_local(normalized)

    async def modify_booking(
        self,
        *,
        booking_id: str,
        agent_id: str,
        preferred_date: str | None = None,
        preferred_time: str | None = None,
        location: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        normalized = booking_id.strip().upper()
        if not normalized:
            raise BackendCommunicationError("booking_id is required")
        google_bundle = await self._google_calendar_bundle(agent_id)
        if google_bundle:
            business_payload, agent, access_token, refresh_token = google_bundle
            if not self._allows_booking_modification(agent):
                return {
                    "status": "policy_restricted",
                    "booking_ref": normalized,
                    "message": "This business does not currently allow booking modifications through the AI assistant.",
                }
            try:
                result = await self.google_workspace.update_booking_event(
                    access_token=access_token,
                    refresh_token=refresh_token,
                    booking_id=normalized,
                    preferred_date=preferred_date,
                    preferred_time=preferred_time,
                    location=location,
                    notes=notes,
                    timezone=str(business_payload.get("timezone") or "UTC"),
                )
                if result.get("status") == "updated":
                    self._cache_booking_payload(result)
                return result
            except Exception as exc:  # noqa: BLE001
                logger.exception("Booking modification failed")
                return {
                    "status": "error",
                    "booking_ref": normalized,
                    "message": f"Booking modification failed: {exc}",
                }

        calendly_bundle = await self._calendly_bundle(agent_id)
        if calendly_bundle:
            _, agent, _, _ = calendly_bundle
            if not self._allows_booking_modification(agent):
                return {
                    "status": "policy_restricted",
                    "booking_ref": normalized,
                    "message": "This business does not currently allow booking modifications through the AI assistant.",
                }
            cached = self._runtime_bookings.get(normalized, {})
            reschedule_url = str(cached.get("reschedule_url") or "").strip()
            if reschedule_url:
                return {
                    "status": "unsupported",
                    "booking_ref": normalized,
                    "message": (
                        "Calendly does not support rescheduling through the API for this booking. "
                        f"Use this reschedule link instead: {reschedule_url}"
                    ),
                    "reschedule_url": reschedule_url,
                    "provider": "calendly",
                }
            return {
                "status": "unsupported",
                "booking_ref": normalized,
                "message": "Booking modification is not configured for this Calendly booking.",
                "provider": "calendly",
            }

        return {
            "status": "unsupported",
            "booking_ref": normalized,
            "message": "Booking modification is not configured for this business.",
        }

    async def cancel_booking(
        self,
        *,
        booking_id: str,
        agent_id: str,
    ) -> dict[str, Any]:
        normalized = booking_id.strip().upper()
        if not normalized:
            raise BackendCommunicationError("booking_id is required")
        google_bundle = await self._google_calendar_bundle(agent_id)
        if google_bundle:
            _, agent, access_token, refresh_token = google_bundle
            if not self._allows_booking_cancellation(agent):
                return {
                    "status": "policy_restricted",
                    "booking_ref": normalized,
                    "message": "This business does not currently allow booking cancellations through the AI assistant.",
                }
            try:
                result = await self.google_workspace.cancel_booking_event(
                    access_token=access_token,
                    refresh_token=refresh_token,
                    booking_id=normalized,
                )
                for key in filter(None, [result.get("booking_ref"), result.get("external_booking_id")]):
                    cached = dict(self._runtime_bookings.get(str(key), {}))
                    cached.update(result)
                    self._runtime_bookings[str(key)] = cached
                return result
            except Exception as exc:  # noqa: BLE001
                logger.exception("Booking cancellation failed")
                return {
                    "status": "error",
                    "booking_ref": normalized,
                    "message": f"Booking cancellation failed: {exc}",
                }

        calendly_bundle = await self._calendly_bundle(agent_id)
        if calendly_bundle:
            _, agent, access_token, refresh_token = calendly_bundle
            if not self._allows_booking_cancellation(agent):
                return {
                    "status": "policy_restricted",
                    "booking_ref": normalized,
                    "message": "This business does not currently allow booking cancellations through the AI assistant.",
                }
            cached = dict(self._runtime_bookings.get(normalized, {}))
            event_uuid = str(cached.get("external_booking_id") or "").strip()
            if not event_uuid:
                return {
                    "status": "missing_id",
                    "booking_ref": normalized,
                    "message": "I need the original Calendly booking reference to cancel this booking.",
                    "provider": "calendly",
                }
            try:
                result = await self.calendly.cancel_booking(
                    access_token=access_token,
                    refresh_token=refresh_token,
                    event_uuid=event_uuid,
                    booking_ref=str(cached.get("booking_ref") or normalized),
                )
                cached.update(result)
                self._cache_booking_payload(cached)
                return cached
            except Exception as exc:  # noqa: BLE001
                logger.exception("Calendly booking cancellation failed")
                return {
                    "status": "error",
                    "booking_ref": normalized,
                    "message": f"Booking cancellation failed: {exc}",
                    "provider": "calendly",
                }

        return {
            "status": "unsupported",
            "booking_ref": normalized,
            "message": "Booking cancellation is not configured for this business.",
        }

    def _track_local(self, booking_id: str) -> dict[str, Any]:
        if booking_id in self._runtime_bookings:
            return self._runtime_bookings[booking_id]

        db = self._load_dummy_db()
        bookings = db.get("bookings", {}) if isinstance(db, dict) else {}
        payload = bookings.get(booking_id)
        if payload:
            return payload

        # Try matching by numeric-only variant (for spoken booking IDs like "12614").
        requested_digits = re.sub(r"\D", "", booking_id)
        if requested_digits:
            for key, value in self._runtime_bookings.items():
                candidate_digits = re.sub(r"\D", "", key)
                if candidate_digits.endswith(requested_digits) or requested_digits.endswith(candidate_digits):
                    return value
            for key, value in bookings.items():
                candidate_digits = re.sub(r"\D", "", key)
                if candidate_digits and (candidate_digits.endswith(requested_digits) or requested_digits.endswith(candidate_digits)):
                    return value

        return {
            "status": "not_found",
            "booking_ref": booking_id,
            "message": "Booking ID was not found in current records.",
        }
