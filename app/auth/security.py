import base64
import hashlib
import hmac
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt

logger = logging.getLogger(__name__)

# Configurable JWT parameters from environment
DEFAULT_JWT_SECRET = "insecure-enterprise-rag-secret-key-change-in-production"
JWT_ALGORITHM = "HS256"


def get_access_token_expire_minutes() -> int:
    """
    Returns JWT access token expiration duration in minutes.
    Defaults to 60 minutes in production, 480 minutes (8 hours) in development.
    Can be overridden explicitly via ACCESS_TOKEN_EXPIRE_MINUTES.
    """
    env_override = os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "").strip()
    if env_override.isdigit():
        return int(env_override)
    env = os.getenv("ENVIRONMENT", "development").strip().lower()
    if env in ("production", "prod", "staging"):
        return 60
    return 480


def is_cookie_secure() -> bool:
    """
    Determines whether authentication cookies must set the Secure flag.
    Returns True when ENVIRONMENT is production/staging or COOKIE_SECURE is true.
    Returns False in local development so cookies can be transmitted over plain HTTP.
    """
    explicit = os.getenv("COOKIE_SECURE", "").strip().lower()
    if explicit in ("true", "1", "yes"):
        return True
    if explicit in ("false", "0", "no"):
        return False
    env = os.getenv("ENVIRONMENT", "development").strip().lower()
    return env in ("production", "prod", "staging")


def get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        if os.getenv("ENVIRONMENT", "").lower() == "production":
            raise ValueError("JWT_SECRET_KEY environment variable must be set in production.")
        return DEFAULT_JWT_SECRET
    return secret


# ---------------------------------------------------------------------------
# Password Hashing & Verification (bcrypt)
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """
    Hashes a password using bcrypt with salt rounds.
    Rejects empty or short passwords.
    """
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verifies a plaintext password against a bcrypt hash.
    Safe against timing attacks and malformed hashes.
    """
    if not plain_password or not hashed_password:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception as exc:
        logger.warning("Password verification encountered an error: %s", exc)
        return False


# ---------------------------------------------------------------------------
# RFC 7519 Compliant JSON Web Token (JWT) HS256 Implementation
# ---------------------------------------------------------------------------

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    rem = len(data) % 4
    if rem:
        data += "=" * (4 - rem)
    return base64.urlsafe_b64decode(data.encode("utf-8"))


def create_access_token(
    data: Dict[str, Any],
    expires_delta: Optional[timedelta] = None,
    secret_key: Optional[str] = None,
) -> str:
    """
    Creates an RFC 7519 compliant JSON Web Token signed with HMAC-SHA256.
    """
    payload = data.copy()
    now = datetime.now(timezone.utc)
    if expires_delta is not None:
        expire = now + expires_delta
    else:
        expire = now + timedelta(minutes=get_access_token_expire_minutes())

    payload["exp"] = int(expire.timestamp())
    payload["iat"] = int(now.timestamp())

    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")

    encoded_header = _b64url_encode(header_bytes)
    encoded_payload = _b64url_encode(payload_bytes)

    signing_input = f"{encoded_header}.{encoded_payload}"
    key = (secret_key or get_jwt_secret()).encode("utf-8")

    signature = hmac.new(key, signing_input.encode("utf-8"), hashlib.sha256).digest()
    encoded_signature = _b64url_encode(signature)

    return f"{signing_input}.{encoded_signature}"


def decode_access_token(token: str, secret_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Validates and decodes an RFC 7519 JSON Web Token.
    Checks signature using timing-safe comparison and checks token expiration.
    Raises ValueError on invalid token, signature failure, or expiry.
    """
    if not token or not isinstance(token, str):
        raise ValueError("Token must be a non-empty string.")

    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT format: token must contain 3 segments.")

    encoded_header, encoded_payload, encoded_signature = parts

    # 1. Pinned header and algorithm verification
    try:
        header_bytes = _b64url_decode(encoded_header)
        header = json.loads(header_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed token header.") from exc

    if not isinstance(header, dict) or header.get("alg") != JWT_ALGORITHM:
        raise ValueError(f"Unsupported or invalid algorithm: expected {JWT_ALGORITHM}.")

    # 2. Cryptographic signature verification (constant-time)
    signing_input = f"{encoded_header}.{encoded_payload}"
    key = (secret_key or get_jwt_secret()).encode("utf-8")

    expected_signature = hmac.new(key, signing_input.encode("utf-8"), hashlib.sha256).digest()

    try:
        actual_signature = _b64url_decode(encoded_signature)
    except Exception as exc:
        raise ValueError("Malformed token signature encoding.") from exc

    if not hmac.compare_digest(expected_signature, actual_signature):
        raise ValueError("Invalid token signature.")

    # 3. Payload decoding & claim validation
    try:
        payload_bytes = _b64url_decode(encoded_payload)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError("Malformed token payload.") from exc

    if not isinstance(payload, dict):
        raise ValueError("Token payload must be a JSON object.")

    current_ts = datetime.now(timezone.utc).timestamp()

    # 4. Issued-at (iat) verification
    iat = payload.get("iat")
    if iat is not None:
        try:
            iat_ts = float(iat)
            if iat_ts > current_ts + 60:  # Allow 60s max clock skew
                raise ValueError("Token issued in the future.")
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid issued-at claim format.") from exc

    # 5. Expiration (exp) verification
    exp = payload.get("exp")
    if exp is None:
        raise ValueError("Token missing expiration claim (exp).")

    try:
        exp_ts = float(exp)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid expiration claim format.") from exc

    if current_ts > exp_ts:
        raise ValueError("Token has expired.")

    return payload
