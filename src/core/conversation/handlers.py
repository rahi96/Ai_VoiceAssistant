"""Tool-call executors for the conversation engine.

Instead of managing a rigid intake flow, these handlers execute
actions requested by the LLM via function calls:
  - submit_booking  →  sends data to backend
  - track_booking   →  queries booking status
  - transfer_to_human → returns transfer instruction
  - end_call        →  returns hangup instruction
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger


def _normalize_location_tokens(value: str) -> set[str]:
    text = (value or "").lower()
    text = text.replace(",", " ")
    text = " ".join(text.split())
    parts = [part for part in re.split(r"[^a-z0-9]+", text) if part and len(part) > 1]
    stopwords = {"city", "area", "district", "state", "country", "within", "located", "bangladesh"}
    return {part for part in parts if part not in stopwords}


def _location_in_coverage(location: str, coverage_country: str, coverage_areas: list[str]) -> bool:
    location_lower = (location or "").lower().strip()
    if not location_lower:
        return False

    if coverage_country and coverage_country.lower() in location_lower:
        return True

    location_tokens = _normalize_location_tokens(location)
    if not location_tokens:
        return False

    for area in coverage_areas:
        area_lower = (area or "").lower().strip()
        if area_lower and (area_lower in location_lower or location_lower in area_lower):
            return True
        area_tokens = _normalize_location_tokens(area)
        if area_tokens and (area_tokens <= location_tokens or location_tokens <= area_tokens or bool(area_tokens & location_tokens)):
            return True
    return False


async def execute_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    backend_client: Any,
    agent_config: Any,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    """Route a tool call to the appropriate handler and return structured result."""

    if tool_name == "submit_booking":
        return await _handle_submit_booking(arguments, backend_client, agent_config, session_state)

    if tool_name == "track_booking":
        return await _handle_track_booking(arguments, backend_client, agent_config, session_state)

    if tool_name == "modify_booking":
        return await _handle_modify_booking(arguments, backend_client, agent_config, session_state)

    if tool_name == "cancel_booking":
        return await _handle_cancel_booking(arguments, backend_client, agent_config, session_state)

    if tool_name == "transfer_to_human":
        return _handle_transfer(arguments, agent_config, session_state)

    if tool_name == "end_call":
        return _handle_end_call(arguments, session_state)

    logger.warning("Unknown tool call", tool_name=tool_name)
    return {"status": "error", "message": f"Unknown tool: {tool_name}"}


async def _handle_submit_booking(
    args: dict[str, Any],
    backend_client: Any,
    agent_config: Any,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    """Submit a booking via the backend client."""
    service_type = args.get("service_type", "")
    location = args.get("location", "")
    preferred_time = args.get("preferred_time", "")
    preferred_date = args.get("preferred_date", "")
    customer_name = args.get("customer_name", "")
    customer_phone = args.get("customer_phone", "")
    guest_count = args.get("guest_count")

    existing_customer = session_state.get("customer_details", {})
    existing_booking = session_state.get("order_or_booking", {})
    service_type = service_type or existing_booking.get("service_type", "")
    location = location or existing_customer.get("location") or existing_booking.get("location", "")
    preferred_time = preferred_time or existing_booking.get("preferred_time", "")
    preferred_date = preferred_date or existing_booking.get("preferred_date", "")
    customer_name = customer_name or existing_customer.get("name", "")
    customer_phone = customer_phone or existing_customer.get("phone_number", "")
    if guest_count in (None, ""):
        guest_count = existing_booking.get("guest_count")

    session_state["interaction_type"] = "booking"
    session_state["customer_details"] = {
        **session_state.get("customer_details", {}),
        **({"name": customer_name} if customer_name else {}),
        **({"phone_number": customer_phone} if customer_phone else {}),
        **({"location": location} if location else {}),
        **({"guest_count": guest_count} if guest_count not in (None, "") else {}),
    }
    session_state["order_or_booking"] = {
        **session_state.get("order_or_booking", {}),
        "type": "booking",
        "interaction_type": "booking",
        **({"service_type": service_type} if service_type else {}),
        **({"location": location} if location else {}),
        **({"preferred_date": preferred_date} if preferred_date else {}),
        **({"preferred_time": preferred_time} if preferred_time else {}),
        **({"guest_count": guest_count} if guest_count not in (None, "") else {}),
        "status": session_state.get("order_or_booking", {}).get("status", "pending"),
    }

    # Validate coverage
    if agent_config.coverage_areas:
        if not _location_in_coverage(location, getattr(agent_config, "coverage_country", ""), list(agent_config.coverage_areas)):
            return {
                "status": "out_of_coverage",
                "message": (
                    f"The location '{location}' appears to be outside our service area. "
                    f"We currently serve {agent_config.coverage_country or 'select areas'}, "
                    f"including {', '.join(agent_config.coverage_areas[:5])}."
                ),
            }

    # Validate service matches catalog
    matched_service = service_type
    if agent_config.service_catalog:
        catalog_names = [svc.name.lower() for svc in agent_config.service_catalog]
        if service_type.lower() not in catalog_names:
            # Try fuzzy match
            for svc in agent_config.service_catalog:
                if any(kw in service_type.lower() for kw in (svc.keywords or [])):
                    matched_service = svc.name
                    break
                if service_type.lower() in svc.name.lower() or svc.name.lower() in service_type.lower():
                    matched_service = svc.name
                    break

    # Build comprehensive booking answers
    answers: dict[str, Any] = {
        "service_type": matched_service,
        "location": location,
        "preferred_date": preferred_date,
        "preferred_time": preferred_time,
    }
    # Customer info
    if customer_name:
        answers["customer_name"] = customer_name
    if customer_phone:
        answers["customer_phone"] = customer_phone
    if guest_count not in (None, ""):
        answers["guest_count"] = guest_count
    # Service-specific details
    if args.get("property_type"):
        answers["property_type"] = args["property_type"]
    if args.get("num_rooms"):
        answers["num_rooms"] = args["num_rooms"]
    if args.get("specific_areas"):
        answers["specific_areas"] = args["specific_areas"]
    if args.get("allergy_info"):
        answers["allergy_info"] = args["allergy_info"]
    if args.get("issue_description"):
        answers["issue_description"] = args["issue_description"]
    if args.get("urgency"):
        answers["urgency"] = args["urgency"]
    if args.get("special_instructions"):
        answers["special_instructions"] = args["special_instructions"]

    try:
        result = await backend_client.book_service(
            agent_id=agent_config.agent_id,
            answers=answers,
        )

        booking_ref = str(result.get("booking_ref") or "").strip()
        short_id = str(result.get("short_booking_id") or "").strip()
        result_status = str(result.get("status") or "").strip().lower()
        success_statuses = {"confirmed", "scheduled", "created", "booked", "completed"}
        has_reference = bool(booking_ref or short_id)
        is_success = result_status in success_statuses and has_reference
        normalized_status = "confirmed" if is_success else (result_status or "error")
        user_message = str(result.get("message") or "").strip()
        if not is_success and normalized_status in success_statuses:
            # Provider returned a success-like status but no usable booking reference.
            normalized_status = "error"
            if not user_message:
                user_message = (
                    "I couldn't finalize your booking in the connected scheduling system right now. "
                    "Please try again shortly or let me connect you to a human agent."
                )

        # Store in session state for later reference
        session_state["last_booking_ref"] = booking_ref
        session_state["last_short_id"] = short_id
        session_state["booking_completed"] = is_success
        session_state["interaction_type"] = "booking"
        session_state["customer_details"] = {
            **session_state.get("customer_details", {}),
            "name": customer_name,
            "phone_number": customer_phone,
            "location": location,
        }
        session_state["order_or_booking"] = {
            "type": "booking",
            "service_type": matched_service,
            "location": location,
            "preferred_date": preferred_date,
            "preferred_time": preferred_time,
            "booking_ref": booking_ref,
            "short_booking_id": short_id,
            "status": normalized_status,
            **({"guest_count": guest_count} if guest_count not in (None, "") else {}),
            "service_specific_details": {
                key: value
                for key, value in answers.items()
                if key not in {"service_type", "location", "preferred_date", "preferred_time", "customer_name", "customer_phone", "guest_count"}
                and value not in (None, "")
            },
        }
        session_state["intake_answers"] = {
            key: value
            for key, value in answers.items()
            if value not in (None, "")
        }

        return {
            "status": normalized_status,
            "booking_ref": booking_ref,
            "short_booking_id": short_id,
            "message": user_message or ("Booking confirmed." if is_success else "I couldn't finalize your booking right now."),
            "service": matched_service,
            "location": location,
            "date": preferred_date,
            "time": preferred_time,
        }

    except Exception as exc:  # noqa: BLE001
        logger.exception("Booking failed")
        return {
            "status": "error",
            "message": f"Booking failed: {exc}. Would you like me to try again or transfer to a human?",
        }


async def _handle_track_booking(
    args: dict[str, Any],
    backend_client: Any,
    agent_config: Any,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    """Look up booking status from the backend."""
    booking_id = args.get("booking_id", "").strip()

    if not booking_id:
        return {"status": "missing_id", "message": "No booking ID provided."}

    try:
        result = await backend_client.track_booking(booking_id, agent_id=agent_config.agent_id)
        session_state["interaction_type"] = "tracking"
        session_state["order_or_booking"] = {
            "type": "tracking",
            "booking_ref": result.get("booking_ref", booking_id),
            "status": result.get("status", "unknown"),
            "service_name": result.get("service_name"),
            "location": result.get("location"),
            "preferred_time": result.get("preferred_time"),
        }
        return {
            "status": result.get("status", "unknown"),
            "booking_ref": result.get("booking_ref", booking_id),
            "message": result.get("message", ""),
            "service_name": result.get("service_name"),
            "location": result.get("location"),
            "preferred_time": result.get("preferred_time"),
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("Tracking failed")
        return {"status": "error", "message": f"Could not look up booking: {exc}"}


async def _handle_modify_booking(
    args: dict[str, Any],
    backend_client: Any,
    agent_config: Any,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    booking_id = args.get("booking_id", "").strip()

    if not booking_id:
        return {"status": "missing_id", "message": "No booking ID provided."}

    try:
        result = await backend_client.modify_booking(
            booking_id=booking_id,
            agent_id=agent_config.agent_id,
            preferred_date=args.get("preferred_date"),
            preferred_time=args.get("preferred_time"),
            location=args.get("location"),
            notes=args.get("notes"),
        )
        session_state["interaction_type"] = "booking"
        session_state["order_or_booking"] = {
            **session_state.get("order_or_booking", {}),
            "type": "booking",
            "booking_ref": result.get("booking_ref", booking_id),
            "status": result.get("status", "updated"),
            **({"preferred_date": args.get("preferred_date")} if args.get("preferred_date") else {}),
            **({"preferred_time": args.get("preferred_time")} if args.get("preferred_time") else {}),
            **({"location": args.get("location")} if args.get("location") else {}),
        }
        return result
    except Exception as exc:  # noqa: BLE001
        logger.exception("Modify booking failed")
        return {"status": "error", "message": f"Could not modify booking: {exc}"}


async def _handle_cancel_booking(
    args: dict[str, Any],
    backend_client: Any,
    agent_config: Any,
    session_state: dict[str, Any],
) -> dict[str, Any]:
    booking_id = args.get("booking_id", "").strip()

    if not booking_id:
        return {"status": "missing_id", "message": "No booking ID provided."}

    try:
        result = await backend_client.cancel_booking(
            booking_id=booking_id,
            agent_id=agent_config.agent_id,
        )
        session_state["interaction_type"] = "booking"
        session_state["order_or_booking"] = {
            **session_state.get("order_or_booking", {}),
            "type": "booking",
            "booking_ref": result.get("booking_ref", booking_id),
            "status": result.get("status", "cancelled"),
        }
        return result
    except Exception as exc:  # noqa: BLE001
        logger.exception("Cancel booking failed")
        return {"status": "error", "message": f"Could not cancel booking: {exc}"}


def _handle_transfer(args: dict[str, Any], agent_config: Any, session_state: dict[str, Any]) -> dict[str, Any]:
    """Return transfer instruction."""
    reason = args.get("reason", "caller requested")
    phone = agent_config.fallback_phone

    if not phone:
        return {
            "status": "no_agent",
            "message": "No human agent is available right now. Please try again later.",
        }

    session_state["transferred"] = True
    session_state["interaction_type"] = session_state.get("interaction_type") or "transfer"
    session_state["transfer_reason"] = reason
    return {
        "status": "transferring",
        "transfer_number": phone,
        "reason": reason,
        "message": f"Transferring to human agent: {reason}",
    }


def _handle_end_call(args: dict[str, Any], session_state: dict[str, Any]) -> dict[str, Any]:
    """Return call-ending instruction."""
    farewell = args.get("farewell_message", "Thank you for calling. Goodbye!")
    session_state["ended_by_agent"] = True
    return {
        "status": "ended",
        "farewell_message": farewell,
    }
