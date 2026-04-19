from __future__ import annotations

from typing import Any

from loguru import logger

try:
    from pymongo import ASCENDING, MongoClient
    from pymongo.collection import Collection
except ImportError:  # pragma: no cover - handled at runtime when Mongo is configured
    MongoClient = None  # type: ignore[assignment]
    Collection = Any  # type: ignore[misc,assignment]
    ASCENDING = 1  # type: ignore[assignment]


class MongoRoutingStore:
    """Persistent phone routing store backed by MongoDB."""

    def __init__(
        self,
        *,
        mongo_url: str,
        database_name: str,
        collection_name: str,
        server_selection_timeout_ms: int = 2_000,
    ) -> None:
        if MongoClient is None:
            raise RuntimeError("pymongo is required to use MongoRoutingStore")

        self._client = MongoClient(
            mongo_url,
            serverSelectionTimeoutMS=server_selection_timeout_ms,
            uuidRepresentation="standard",
        )
        self._collection: Collection = self._client[database_name][collection_name]
        self._ensure_indexes()

    def close(self) -> None:
        self._client.close()

    def ping(self) -> bool:
        try:
            self._client.admin.command("ping")
            return True
        except Exception:  # noqa: BLE001
            logger.warning("Mongo routing store ping failed")
            return False

    def bind_phone_number(
        self,
        *,
        agent_id: str,
        phone_number: str,
        phone_number_sid: str = "",
        friendly_name: str = "",
    ) -> dict[str, str]:
        normalized = self._normalize_phone_number(phone_number)
        document = {
            "agent_id": str(agent_id),
            "phone_number": normalized,
            "phone_number_sid": phone_number_sid or "",
            "friendly_name": friendly_name or "",
        }

        self._collection.delete_many(
            {
                "$or": [
                    {"agent_id": str(agent_id)},
                    {"phone_number": normalized},
                    *([{"phone_number_sid": phone_number_sid}] if phone_number_sid else []),
                ]
            }
        )
        self._collection.insert_one(document)
        return document

    def set_call_forwarding(self, *, agent_id: str, forwarding_number: str) -> dict[str, str]:
        self._collection.update_one(
            {"agent_id": str(agent_id)},
            {"$set": {"agent_id": str(agent_id), "forwarding_number": forwarding_number}},
            upsert=True,
        )
        return {"agent_id": str(agent_id), "forwarding_number": forwarding_number}

    def get_phone_assignment(self, agent_id: str) -> dict[str, str] | None:
        record = self._collection.find_one({"agent_id": str(agent_id)}, {"_id": 0})
        return self._serialize_assignment(record)

    def rebind_phone_number(
        self,
        *,
        agent_id: str,
        phone_number: str,
        phone_number_sid: str = "",
        friendly_name: str = "",
    ) -> dict[str, str]:
        return self.bind_phone_number(
            agent_id=agent_id,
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
        filters: list[dict[str, str]] = []
        if agent_id:
            filters.append({"agent_id": str(agent_id)})
        if phone_number:
            filters.append({"phone_number": self._normalize_phone_number(phone_number)})
        if phone_number_sid:
            filters.append({"phone_number_sid": phone_number_sid})
        if not filters:
            return None

        record = self._collection.find_one_and_delete({"$or": filters}, {"_id": 0})
        return self._serialize_assignment(record)

    def resolve_agent_id_for_inbound(self, phone_number: str) -> str | None:
        normalized = self._normalize_phone_number(phone_number)
        record = self._collection.find_one({"phone_number": normalized}, {"agent_id": 1, "_id": 0})
        if not record:
            return None
        value = record.get("agent_id")
        return str(value) if value else None

    def _ensure_indexes(self) -> None:
        self._collection.create_index([("agent_id", ASCENDING)], unique=True, name="uniq_agent_id")
        self._collection.create_index(
            [("phone_number", ASCENDING)],
            unique=True,
            sparse=True,
            name="uniq_phone_number",
        )
        self._collection.create_index(
            [("phone_number_sid", ASCENDING)],
            unique=True,
            sparse=True,
            name="uniq_phone_number_sid",
        )

    @staticmethod
    def _normalize_phone_number(phone_number: str) -> str:
        return phone_number.strip()

    @staticmethod
    def _serialize_assignment(record: dict[str, Any] | None) -> dict[str, str] | None:
        if not record:
            return None

        payload = {
            "phone_number": str(record.get("phone_number") or ""),
            "phone_number_sid": str(record.get("phone_number_sid") or ""),
            "friendly_name": str(record.get("friendly_name") or ""),
        }
        forwarding_number = record.get("forwarding_number")
        if forwarding_number:
            payload["forwarding_number"] = str(forwarding_number)
        agent_id = record.get("agent_id")
        if agent_id:
            payload["agent_id"] = str(agent_id)
        return payload
