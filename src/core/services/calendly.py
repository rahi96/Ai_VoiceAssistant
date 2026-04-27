from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

from httpx import AsyncClient, HTTPError, HTTPStatusError

from src.api.exceptions import BackendCommunicationError
from src.core.services.google_workspace import GoogleWorkspaceService


class CalendlyService:
    BASE_URL = "https://api.calendly.com"
    TOKEN_URL = "https://auth.calendly.com/oauth/token"

    def __init__(
        self,
        *,
        client: AsyncClient,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> None:
        self.client = client
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()

    async def create_booking(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        service_name: str,
        customer_name: str,
        customer_phone: str,
        customer_email: str | None,
        preferred_date: str,
        preferred_time: str,
        location: str,
        timezone: str | None,
        notes: str = "",
    ) -> dict[str, Any]:
        user = await self._request("GET", "/users/me", access_token=access_token, refresh_token=refresh_token)
        user_resource = user.get("resource") or {}
        organization_uri = str(user_resource.get("current_organization") or "").strip()
        if not organization_uri:
            raise BackendCommunicationError("Calendly user profile is missing an organization URI.")

        event_types = await self._list_event_types(
            access_token=access_token,
            refresh_token=refresh_token,
            organization_uri=organization_uri,
        )
        event_type = self._select_event_type(event_types, requested_service=service_name)
        if not event_type:
            raise BackendCommunicationError("No active Calendly event type is available for booking.")

        requested_start = self._parse_schedule(preferred_date, preferred_time, timezone or user_resource.get("timezone"))
        if not requested_start:
            raise BackendCommunicationError("Could not determine a valid booking date and time for Calendly.")

        slot = await self._find_available_slot(
            access_token=access_token,
            refresh_token=refresh_token,
            event_type_uri=str(event_type.get("uri") or ""),
            requested_start=requested_start,
        )
        if not slot:
            raise BackendCommunicationError("No Calendly availability was found for the requested date and time.")

        booking_ref = self._make_booking_ref()
        short_booking_id = booking_ref.split("-", 1)[-1][-5:]
        invitee_payload: dict[str, Any] = {
            "name": customer_name or "Guest",
            "email": customer_email or self._synthetic_email(short_booking_id),
            "timezone": self._normalize_timezone(timezone or user_resource.get("timezone")),
        }
        location_payload = self._build_location_payload(event_type, location)
        body: dict[str, Any] = {
            "event_type": event_type.get("uri"),
            "start_time": slot.get("start_time"),
            "invitee": invitee_payload,
        }
        if location_payload is not None:
            body["location"] = location_payload

        questions_and_answers: list[dict[str, str]] = []
        if customer_phone:
            questions_and_answers.append({"question": "Customer phone", "answer": customer_phone})
        if location:
            questions_and_answers.append({"question": "Location", "answer": location})
        if notes:
            questions_and_answers.append({"question": "Notes", "answer": notes})
        questions_and_answers.append({"question": "Booking reference", "answer": booking_ref})
        if questions_and_answers:
            body["questions_and_answers"] = questions_and_answers

        created = await self._request(
            "POST",
            "/invitees",
            access_token=access_token,
            refresh_token=refresh_token,
            json=body,
        )
        resource = created.get("resource") or {}
        event_uri = str(resource.get("event") or "").strip()
        invitee_uri = str(resource.get("uri") or "").strip()
        cancel_url = resource.get("cancel_url")
        reschedule_url = resource.get("reschedule_url")
        event_uuid = event_uri.rsplit("/", 1)[-1] if event_uri else ""

        return {
            "provider": "calendly",
            "status": "confirmed",
            "booking_ref": booking_ref,
            "short_booking_id": short_booking_id,
            "external_booking_id": event_uuid or event_uri or invitee_uri,
            "event_uri": event_uri or None,
            "invitee_uri": invitee_uri or None,
            "cancel_url": cancel_url,
            "reschedule_url": reschedule_url,
            "service_name": event_type.get("name") or service_name,
            "location": location,
            "preferred_date": preferred_date,
            "preferred_time": preferred_time,
            "message": (
                f"Booking {booking_ref} is confirmed for {event_type.get('name') or service_name}"
                f"{f' in {location}' if location else ''}"
                f"{f' on {preferred_date}' if preferred_date else ''}"
                f"{f' at {preferred_time}' if preferred_time else ''}. "
                f"Your booking reference is {short_booking_id}."
            ),
            "raw": created,
        }

    async def get_booking(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        event_uuid: str,
        booking_ref: str | None = None,
        short_booking_id: str | None = None,
        invitee_uri: str | None = None,
    ) -> dict[str, Any]:
        event = await self._request(
            "GET",
            f"/scheduled_events/{quote(event_uuid, safe='')}",
            access_token=access_token,
            refresh_token=refresh_token,
        )
        resource = event.get("resource") or {}
        invitee = None
        if invitee_uri:
            invitee_uuid = invitee_uri.rsplit("/", 1)[-1]
            try:
                invitee = await self._request(
                    "GET",
                    f"/scheduled_events/{quote(event_uuid, safe='')}/invitees/{quote(invitee_uuid, safe='')}",
                    access_token=access_token,
                    refresh_token=refresh_token,
                )
            except BackendCommunicationError:
                invitee = None
        return self._event_payload(
            event_resource=resource,
            invitee_resource=(invitee or {}).get("resource") if invitee else None,
            booking_ref=booking_ref,
            short_booking_id=short_booking_id,
        )

    async def cancel_booking(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        event_uuid: str,
        booking_ref: str | None = None,
        reason: str = "Cancelled by AI assistant",
    ) -> dict[str, Any]:
        await self._request(
            "POST",
            f"/scheduled_events/{quote(event_uuid, safe='')}/cancellation",
            access_token=access_token,
            refresh_token=refresh_token,
            json={"reason": reason},
        )
        return {
            "status": "cancelled",
            "booking_ref": booking_ref or event_uuid,
            "external_booking_id": event_uuid,
            "message": f"Booking {booking_ref or event_uuid} has been cancelled.",
            "provider": "calendly",
        }

    async def _list_event_types(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        organization_uri: str,
    ) -> list[dict[str, Any]]:
        payload = await self._request(
            "GET",
            "/event_types",
            access_token=access_token,
            refresh_token=refresh_token,
            params={"organization": organization_uri, "count": 100},
        )
        collection = payload.get("collection") or []
        return [item for item in collection if isinstance(item, dict) and item.get("active", True)]

    async def _find_available_slot(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        event_type_uri: str,
        requested_start: datetime,
    ) -> dict[str, Any] | None:
        range_start = requested_start.replace(hour=0, minute=0, second=0, microsecond=0)
        range_end = range_start + timedelta(days=1)
        payload = await self._request(
            "GET",
            "/event_type_available_times",
            access_token=access_token,
            refresh_token=refresh_token,
            params={
                "event_type": event_type_uri,
                "start_time": range_start.isoformat().replace("+00:00", "Z"),
                "end_time": range_end.isoformat().replace("+00:00", "Z"),
            },
        )
        slots = payload.get("collection") or []
        if not slots:
            return None

        exact = None
        nearest = None
        nearest_delta = None
        for slot in slots:
            if not isinstance(slot, dict):
                continue
            start_text = str(slot.get("start_time") or "")
            try:
                slot_start = datetime.fromisoformat(start_text.replace("Z", "+00:00"))
            except ValueError:
                continue
            delta = abs((slot_start - requested_start).total_seconds())
            if slot_start == requested_start:
                exact = slot
                break
            if nearest is None or nearest_delta is None or delta < nearest_delta:
                nearest = slot
                nearest_delta = delta
        return exact or nearest

    def _select_event_type(self, event_types: list[dict[str, Any]], *, requested_service: str) -> dict[str, Any] | None:
        if not event_types:
            return None
        requested = (requested_service or "").strip().lower()
        if requested:
            for item in event_types:
                name = str(item.get("name") or "").strip().lower()
                slug = str(item.get("slug") or "").strip().lower()
                if requested == name or requested == slug:
                    return item
            for item in event_types:
                name = str(item.get("name") or "").strip().lower()
                slug = str(item.get("slug") or "").strip().lower()
                if requested in name or requested in slug or name in requested:
                    return item
        return event_types[0]

    @staticmethod
    def _build_location_payload(event_type: dict[str, Any], location: str) -> dict[str, Any] | None:
        locations = event_type.get("locations") or []
        if not locations or not isinstance(locations, list):
            return None
        first = locations[0] if isinstance(locations[0], dict) else {}
        kind = str(first.get("kind") or "").strip()
        if not kind:
            return None
        payload = {"kind": kind}
        if kind in {"ask_invitee", "outbound_call", "custom", "physical"} and location:
            payload["location"] = location
        return payload

    async def _request(
        self,
        method: str,
        path: str,
        *,
        access_token: str,
        refresh_token: str | None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {access_token}"}
        url = f"{self.BASE_URL}{path}"
        try:
            response = await self.client.request(method, url, headers=headers, json=json, params=params)
            response.raise_for_status()
            return self._json_or_empty(response)
        except HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 401 and refresh_token:
                refreshed = await self.refresh_access_token(refresh_token)
                headers["Authorization"] = f"Bearer {refreshed}"
                retry_response = await self.client.request(method, url, headers=headers, json=json, params=params)
                retry_response.raise_for_status()
                return self._json_or_empty(retry_response)
            raise BackendCommunicationError(self._error_message(exc)) from exc
        except HTTPError as exc:
            raise BackendCommunicationError(str(exc)) from exc

    async def refresh_access_token(self, refresh_token: str) -> str:
        if not self.client_id or not self.client_secret:
            raise BackendCommunicationError("Calendly OAuth client credentials are not configured.")
        response = await self.client.post(
            self.TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": self.client_id,
                "client_secret": self.client_secret,
            },
        )
        try:
            response.raise_for_status()
        except HTTPError as exc:
            raise BackendCommunicationError(f"Failed to refresh Calendly access token: {exc}") from exc
        body = response.json()
        token = str(body.get("access_token") or "").strip()
        if not token:
            raise BackendCommunicationError("Calendly token refresh did not return an access token.")
        return token

    @staticmethod
    def _event_payload(
        *,
        event_resource: dict[str, Any],
        invitee_resource: dict[str, Any] | None,
        booking_ref: str | None,
        short_booking_id: str | None,
    ) -> dict[str, Any]:
        event_uri = str(event_resource.get("uri") or "")
        event_uuid = event_uri.rsplit("/", 1)[-1] if event_uri else ""
        location = event_resource.get("location")
        if isinstance(location, dict):
            location_value = location.get("location") or location.get("join_url") or location.get("status")
        else:
            location_value = location
        return {
            "provider": "calendly",
            "status": "cancelled" if str(event_resource.get("status") or "").lower() == "canceled" else "confirmed",
            "booking_ref": booking_ref or event_uuid,
            "short_booking_id": short_booking_id,
            "external_booking_id": event_uuid,
            "event_uri": event_uri or None,
            "invitee_uri": invitee_resource.get("uri") if invitee_resource else None,
            "cancel_url": invitee_resource.get("cancel_url") if invitee_resource else None,
            "reschedule_url": invitee_resource.get("reschedule_url") if invitee_resource else None,
            "service_name": event_resource.get("name") or event_resource.get("event_type"),
            "location": location_value,
            "preferred_time": event_resource.get("start_time"),
            "preferred_end_time": event_resource.get("end_time"),
            "message": event_resource.get("event_memberships", [{}])[0].get("user") if isinstance(event_resource.get("event_memberships"), list) else "Booking found in Calendly.",
            "raw": {"event": event_resource, "invitee": invitee_resource or {}},
        }

    @staticmethod
    def _json_or_empty(response: Any) -> dict[str, Any]:
        if not response.content:
            return {}
        body = response.json()
        return body if isinstance(body, dict) else {"collection": body}

    @staticmethod
    def _normalize_timezone(value: str | None) -> str:
        return GoogleWorkspaceService._normalize_timezone(value)

    @staticmethod
    def _parse_schedule(preferred_date: str, preferred_time: str, timezone: str | None) -> datetime | None:
        return GoogleWorkspaceService._parse_schedule(preferred_date, preferred_time, timezone)

    @staticmethod
    def _make_booking_ref() -> str:
        return f"CLDY-{uuid.uuid4().hex[:8].upper()}"

    @staticmethod
    def _synthetic_email(short_booking_id: str) -> str:
        return f"booking-{short_booking_id.lower()}@example.invalid"

    @staticmethod
    def _error_message(exc: HTTPStatusError) -> str:
        response = exc.response
        if response is None:
            return str(exc)
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001
            return response.text or str(exc)
        if isinstance(payload, dict):
            title = payload.get("title")
            message = payload.get("message")
            details = payload.get("details")
            if title or message:
                detail_text = f" {details}" if details else ""
                return f"{title or 'Calendly error'}: {message}{detail_text}".strip()
        return str(payload)
