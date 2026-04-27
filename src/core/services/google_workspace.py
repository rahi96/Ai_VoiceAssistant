from __future__ import annotations

import re
import uuid
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from httpx import AsyncClient, HTTPError, HTTPStatusError

from src.api.exceptions import BackendCommunicationError


class GoogleWorkspaceService:
    CALENDAR_BASE_URL = "https://www.googleapis.com/calendar/v3"
    TASKS_BASE_URL = "https://tasks.googleapis.com/tasks/v1"
    TOKEN_URL = "https://oauth2.googleapis.com/token"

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

    async def create_booking_event(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        business_name: str,
        service_name: str,
        customer_name: str,
        customer_phone: str,
        location: str,
        preferred_date: str,
        preferred_time: str,
        timezone: str | None,
        duration_minutes: int,
        notes: str = "",
        calendar_id: str = "primary",
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        start_at = self._parse_schedule(preferred_date, preferred_time, timezone)
        if not start_at:
            raise BackendCommunicationError("Could not determine a valid booking date and time for Google Calendar.")

        booking_ref = self._make_booking_ref()
        short_booking_id = booking_ref.split("-", 1)[-1][-5:]
        end_at = start_at + timedelta(minutes=max(duration_minutes, 15))

        summary_bits = [service_name or "Booking"]
        if customer_name:
            summary_bits.append(customer_name)
        summary = " - ".join(bit for bit in summary_bits if bit)

        description_lines = [
            f"Booking reference: {booking_ref}",
            f"Short booking ID: {short_booking_id}",
        ]
        if customer_phone:
            description_lines.append(f"Customer phone: {customer_phone}")
        if location:
            description_lines.append(f"Location: {location}")
        if notes:
            description_lines.append(f"Notes: {notes}")

        private_meta = {
            "booking_ref": booking_ref,
            "short_booking_id": short_booking_id,
            "service_type": service_name or "",
        }
        for key, value in (metadata or {}).items():
            if value not in (None, ""):
                private_meta[str(key)] = str(value)

        payload = {
            "summary": summary,
            "description": "\n".join(description_lines),
            "location": location or "",
            "start": {
                "dateTime": start_at.isoformat(),
                "timeZone": self._normalize_timezone(timezone),
            },
            "end": {
                "dateTime": end_at.isoformat(),
                "timeZone": self._normalize_timezone(timezone),
            },
            "extendedProperties": {"private": private_meta},
        }

        created = await self._calendar_request(
            "POST",
            f"/calendars/{quote(calendar_id, safe='')}/events",
            access_token=access_token,
            refresh_token=refresh_token,
            json=payload,
        )
        return {
            "provider": "google_calendar",
            "status": "confirmed",
            "booking_ref": booking_ref,
            "short_booking_id": short_booking_id,
            "external_booking_id": created.get("id"),
            "html_link": created.get("htmlLink"),
            "service_name": service_name,
            "location": location,
            "preferred_date": preferred_date,
            "preferred_time": preferred_time,
            "message": (
                f"Booking {booking_ref} is confirmed for {service_name}"
                f"{f' in {location}' if location else ''}"
                f"{f' on {preferred_date}' if preferred_date else ''}"
                f"{f' at {preferred_time}' if preferred_time else ''}. "
                f"Your booking reference is {short_booking_id}."
            ),
            "raw": created,
        }

    async def get_booking_event(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        booking_id: str,
        calendar_id: str = "primary",
    ) -> dict[str, Any] | None:
        event = await self._find_event_by_booking_id(
            access_token=access_token,
            refresh_token=refresh_token,
            booking_id=booking_id,
            calendar_id=calendar_id,
        )
        if not event:
            return None
        return self._event_to_booking_payload(event, requested_booking_id=booking_id)

    async def update_booking_event(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        booking_id: str,
        calendar_id: str = "primary",
        preferred_date: str | None = None,
        preferred_time: str | None = None,
        location: str | None = None,
        notes: str | None = None,
        duration_minutes: int | None = None,
        timezone: str | None = None,
    ) -> dict[str, Any]:
        event = await self._find_event_by_booking_id(
            access_token=access_token,
            refresh_token=refresh_token,
            booking_id=booking_id,
            calendar_id=calendar_id,
        )
        if not event:
            return {
                "status": "not_found",
                "booking_ref": booking_id,
                "message": "Booking ID was not found in Google Calendar records.",
            }

        update_payload: dict[str, Any] = {}
        current_tz = (
            timezone
            or event.get("start", {}).get("timeZone")
            or event.get("end", {}).get("timeZone")
            or "UTC"
        )
        if preferred_date or preferred_time:
            current_start = self._parse_event_datetime(event.get("start", {}).get("dateTime"))
            current_end = self._parse_event_datetime(event.get("end", {}).get("dateTime"))
            current_duration = duration_minutes or self._event_duration_minutes(current_start, current_end)
            base_start = self._parse_schedule(
                preferred_date or current_start.strftime("%d %B %Y"),
                preferred_time or current_start.strftime("%I:%M %p"),
                current_tz,
            )
            if not base_start:
                raise BackendCommunicationError("Could not determine a valid updated date and time for Google Calendar.")
            base_end = base_start + timedelta(minutes=max(current_duration, 15))
            update_payload["start"] = {"dateTime": base_start.isoformat(), "timeZone": self._normalize_timezone(current_tz)}
            update_payload["end"] = {"dateTime": base_end.isoformat(), "timeZone": self._normalize_timezone(current_tz)}

        if location not in (None, ""):
            update_payload["location"] = location
        if notes:
            existing_description = str(event.get("description") or "").strip()
            update_payload["description"] = (existing_description + "\n" + notes).strip()

        updated = await self._calendar_request(
            "PATCH",
            f"/calendars/{quote(calendar_id, safe='')}/events/{quote(str(event.get('id')), safe='')}",
            access_token=access_token,
            refresh_token=refresh_token,
            json=update_payload,
        )
        payload = self._event_to_booking_payload(updated, requested_booking_id=booking_id)
        payload["status"] = "updated"
        payload["message"] = f"Booking {payload.get('booking_ref', booking_id)} has been updated successfully."
        return payload

    async def cancel_booking_event(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        booking_id: str,
        calendar_id: str = "primary",
    ) -> dict[str, Any]:
        event = await self._find_event_by_booking_id(
            access_token=access_token,
            refresh_token=refresh_token,
            booking_id=booking_id,
            calendar_id=calendar_id,
        )
        if not event:
            return {
                "status": "not_found",
                "booking_ref": booking_id,
                "message": "Booking ID was not found in Google Calendar records.",
            }

        await self._calendar_request(
            "DELETE",
            f"/calendars/{quote(calendar_id, safe='')}/events/{quote(str(event.get('id')), safe='')}",
            access_token=access_token,
            refresh_token=refresh_token,
        )
        return {
            "status": "cancelled",
            "booking_ref": self._booking_ref_from_event(event) or booking_id,
            "external_booking_id": event.get("id"),
            "message": f"Booking {self._booking_ref_from_event(event) or booking_id} has been cancelled.",
        }

    async def create_task(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        title: str,
        notes: str = "",
        due_at: datetime | None = None,
        tasklist_id: str = "@default",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"title": title, "notes": notes}
        if due_at:
            payload["due"] = due_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
        created = await self._tasks_request(
            "POST",
            f"/lists/{quote(tasklist_id, safe='')}/tasks",
            access_token=access_token,
            refresh_token=refresh_token,
            json=payload,
        )
        return created

    async def update_task(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        task_id: str,
        title: str | None = None,
        notes: str | None = None,
        due_at: datetime | None = None,
        tasklist_id: str = "@default",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if title is not None:
            payload["title"] = title
        if notes is not None:
            payload["notes"] = notes
        if due_at is not None:
            payload["due"] = due_at.astimezone(UTC).isoformat().replace("+00:00", "Z")
        return await self._tasks_request(
            "PATCH",
            f"/lists/{quote(tasklist_id, safe='')}/tasks/{quote(task_id, safe='')}",
            access_token=access_token,
            refresh_token=refresh_token,
            json=payload,
        )

    async def delete_task(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        task_id: str,
        tasklist_id: str = "@default",
    ) -> None:
        await self._tasks_request(
            "DELETE",
            f"/lists/{quote(tasklist_id, safe='')}/tasks/{quote(task_id, safe='')}",
            access_token=access_token,
            refresh_token=refresh_token,
        )

    async def _find_event_by_booking_id(
        self,
        *,
        access_token: str,
        refresh_token: str | None,
        booking_id: str,
        calendar_id: str,
    ) -> dict[str, Any] | None:
        normalized = booking_id.strip()
        if not normalized:
            return None
        possible_keys = [
            f"booking_ref={normalized}",
            f"short_booking_id={normalized}",
        ]
        for key in possible_keys:
            result = await self._calendar_request(
                "GET",
                f"/calendars/{quote(calendar_id, safe='')}/events",
                access_token=access_token,
                refresh_token=refresh_token,
                params={"privateExtendedProperty": key, "maxResults": 1, "singleEvents": True},
            )
            items = result.get("items") or []
            if items:
                return items[0]

        if normalized.startswith("GCAL-"):
            suffix = normalized.split("-", 1)[-1]
            result = await self._calendar_request(
                "GET",
                f"/calendars/{quote(calendar_id, safe='')}/events",
                access_token=access_token,
                refresh_token=refresh_token,
                params={"privateExtendedProperty": f"short_booking_id={suffix[-5:]}", "maxResults": 1, "singleEvents": True},
            )
            items = result.get("items") or []
            if items:
                return items[0]

        try:
            return await self._calendar_request(
                "GET",
                f"/calendars/{quote(calendar_id, safe='')}/events/{quote(normalized, safe='')}",
                access_token=access_token,
                refresh_token=refresh_token,
            )
        except BackendCommunicationError:
            return None

    async def _calendar_request(
        self,
        method: str,
        path: str,
        *,
        access_token: str,
        refresh_token: str | None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._authorized_request(
            method,
            f"{self.CALENDAR_BASE_URL}{path}",
            access_token=access_token,
            refresh_token=refresh_token,
            json=json,
            params=params,
        )

    async def _tasks_request(
        self,
        method: str,
        path: str,
        *,
        access_token: str,
        refresh_token: str | None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await self._authorized_request(
            method,
            f"{self.TASKS_BASE_URL}{path}",
            access_token=access_token,
            refresh_token=refresh_token,
            json=json,
            params=params,
        )

    async def _authorized_request(
        self,
        method: str,
        url: str,
        *,
        access_token: str,
        refresh_token: str | None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {access_token}"}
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
            raise BackendCommunicationError("Google OAuth client credentials are not configured.")
        payload = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        try:
            response = await self.client.post(self.TOKEN_URL, data=payload)
            response.raise_for_status()
            body = response.json()
            token = str(body.get("access_token") or "").strip()
            if not token:
                raise BackendCommunicationError("Google token refresh did not return an access token.")
            return token
        except HTTPError as exc:
            raise BackendCommunicationError(f"Failed to refresh Google access token: {exc}") from exc

    @staticmethod
    def _json_or_empty(response: Any) -> dict[str, Any]:
        if not response.content:
            return {}
        body = response.json()
        return body if isinstance(body, dict) else {"items": body}

    @staticmethod
    def _normalize_timezone(value: str | None) -> str:
        cleaned = (value or "").strip()
        if "/" in cleaned:
            return cleaned
        aliases = {
            "pacific": "America/Los_Angeles",
            "eastern": "America/New_York",
            "bangladesh": "Asia/Dhaka",
            "dhaka": "Asia/Dhaka",
        }
        return aliases.get(cleaned.lower(), "UTC") if cleaned else "UTC"

    @classmethod
    def _parse_schedule(cls, preferred_date: str, preferred_time: str, timezone: str | None) -> datetime | None:
        tz = cls._timezone_info(timezone)
        date_part = cls._parse_date(preferred_date, timezone)
        time_part = cls._parse_time(preferred_time)
        if not date_part or not time_part:
            return None
        return datetime.combine(date_part, time_part, tzinfo=tz)

    @staticmethod
    def _parse_date(raw: str, timezone: str | None = None) -> date | None:
        text = (raw or "").strip()
        if not text:
            return None
        lowered = text.lower()
        tz = GoogleWorkspaceService._timezone_info(timezone)
        now = datetime.now(tz).date()
        if lowered == "today":
            return now
        if lowered == "tomorrow":
            return now + timedelta(days=1)
        weekday_map = {
            "monday": 0,
            "tuesday": 1,
            "wednesday": 2,
            "thursday": 3,
            "friday": 4,
            "saturday": 5,
            "sunday": 6,
        }
        if lowered in weekday_map:
            target_weekday = weekday_map[lowered]
            days_ahead = (target_weekday - now.weekday()) % 7
            days_ahead = 7 if days_ahead == 0 else days_ahead
            return now + timedelta(days=days_ahead)

        cleaned = re.sub(r"(\d)(st|nd|rd|th)", r"\1", text, flags=re.IGNORECASE).replace(",", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        formats = (
            "%d %B %Y",
            "%d %b %Y",
            "%B %d %Y",
            "%b %d %Y",
            "%d %B",
            "%d %b",
            "%B %d",
            "%b %d",
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%m/%d/%Y",
        )
        for fmt in formats:
            try:
                parsed = datetime.strptime(cleaned, fmt).date()
                if "%Y" not in fmt:
                    parsed = parsed.replace(year=now.year)
                    if parsed < now:
                        parsed = parsed.replace(year=now.year + 1)
                return parsed
            except ValueError:
                continue
        return None

    @classmethod
    def _timezone_info(cls, value: str | None):
        normalized = cls._normalize_timezone(value)
        try:
            return ZoneInfo(normalized)
        except ZoneInfoNotFoundError:
            # Fallback for environments missing tzdata (common on Windows CI/dev).
            fixed_offsets = {
                "UTC": 0,
                "Asia/Dhaka": 6,
                "America/Los_Angeles": -8,
                "America/New_York": -5,
            }
            hours = fixed_offsets.get(normalized, 0)
            return timezone(timedelta(hours=hours))

    @staticmethod
    def _parse_time(raw: str) -> datetime.time | None:
        text = (raw or "").strip()
        if not text:
            return None
        normalized = text.replace(".", "").upper()
        normalized = re.sub(r"\s+", " ", normalized).strip()
        formats = ("%I:%M %p", "%I %p", "%H:%M", "%H%M")
        for fmt in formats:
            try:
                return datetime.strptime(normalized, fmt).time()
            except ValueError:
                continue
        return None

    @staticmethod
    def _make_booking_ref() -> str:
        return f"GCAL-{uuid.uuid4().hex[:8].upper()}"

    @staticmethod
    def _event_duration_minutes(start_at: datetime | None, end_at: datetime | None) -> int:
        if not start_at or not end_at:
            return 60
        return max(int((end_at - start_at).total_seconds() // 60), 15)

    @staticmethod
    def _parse_event_datetime(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    @staticmethod
    def _booking_ref_from_event(event: dict[str, Any]) -> str | None:
        private = (((event.get("extendedProperties") or {}).get("private")) or {})
        return private.get("booking_ref") or private.get("short_booking_id")

    def _event_to_booking_payload(self, event: dict[str, Any], *, requested_booking_id: str) -> dict[str, Any]:
        private = (((event.get("extendedProperties") or {}).get("private")) or {})
        start = event.get("start") or {}
        end = event.get("end") or {}
        status = str(event.get("status") or "confirmed").lower()
        if status == "confirmed":
            normalized_status = "confirmed"
        elif status == "cancelled":
            normalized_status = "cancelled"
        else:
            normalized_status = status or "unknown"
        return {
            "status": normalized_status,
            "booking_ref": private.get("booking_ref") or requested_booking_id,
            "short_booking_id": private.get("short_booking_id"),
            "service_name": private.get("service_type") or event.get("summary"),
            "location": event.get("location"),
            "preferred_time": start.get("dateTime") or start.get("date"),
            "preferred_end_time": end.get("dateTime") or end.get("date"),
            "external_booking_id": event.get("id"),
            "message": event.get("htmlLink") or "Booking record found in Google Calendar.",
            "raw": event,
        }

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
            error = payload.get("error")
            if isinstance(error, dict):
                return str(error.get("message") or payload)
        return str(payload)
