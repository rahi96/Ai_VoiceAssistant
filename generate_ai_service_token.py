from __future__ import annotations

import os
import time
from typing import Any

import jwt
from dotenv import load_dotenv


def generate_service_token(expiry_seconds: int = 60) -> str:
    load_dotenv(".env")

    secret = os.getenv("AI_SERVICE_JWT_SECRET", "").strip()
    issuer = os.getenv("AI_SERVICE_ISSUER", "").strip()

    if not secret:
        raise RuntimeError("AI_SERVICE_JWT_SECRET is not set")
    if not issuer:
        raise RuntimeError("AI_SERVICE_ISSUER is not set")

    now = int(time.time())
    payload: dict[str, Any] = {
        "iss": issuer,
        "iat": now,
        "exp": now + expiry_seconds,
    }

    return jwt.encode(payload, secret, algorithm="HS256")


if __name__ == "__main__":
    print(generate_service_token())
