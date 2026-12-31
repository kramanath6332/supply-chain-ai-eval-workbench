"""Server-side HS256 JWT authentication & least-privilege RBAC dependencies (stdlib only).

Replaces client-asserted `role` and `token_valid` fields with cryptographically
signed Bearer tokens verified on every `/api/v1` request. In local demo mode
(`DEMO_AUTH_MODE=true`), `POST /api/v1/auth/demo-token` mints short-lived signed
tokens for a chosen persona; in production, disable demo mode and configure
`WORKBENCH_JWT_SECRET` from a secret manager / OIDC bridge.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

from fastapi import Depends, Header, HTTPException

from src.router_validator import ROLE_SCOPE_MATRIX
from src.schemas import UserContext, UserRole

_EPHEMERAL_SECRET = secrets.token_hex(32)


def get_jwt_secret() -> str:
    return os.environ.get("WORKBENCH_JWT_SECRET") or _EPHEMERAL_SECRET


def is_demo_auth_mode() -> bool:
    return os.environ.get("DEMO_AUTH_MODE", "true").strip().lower() in ("1", "true", "yes")


class AuthError(HTTPException):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(status_code=status_code, detail=detail)


@dataclass(frozen=True)
class Principal:
    user_id: str
    role: UserRole
    scopes: frozenset[str]
    exp: int
    token_valid: bool = True

    def to_user_context(self) -> UserContext:
        return UserContext(
            user_id=self.user_id,
            role=self.role,
            allowed_scopes=sorted(self.scopes),
            session_token_valid=self.token_valid,
        )


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(txt: str) -> bytes:
    pad = "=" * ((4 - len(txt) % 4) % 4)
    return base64.urlsafe_b64decode((txt + pad).encode("ascii"))


def _sign(signing_input: bytes, secret: str) -> bytes:
    return hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()


def issue_token(
    user_id: str,
    role: UserRole,
    ttl_seconds: int = 3600,
    scopes: Optional[List[str]] = None,
) -> str:
    """Mint an HS256 RFC 7519 JWT with server-derived role scopes."""
    now = int(time.time())
    role_scopes = sorted(ROLE_SCOPE_MATRIX.get(role, set()))
    effective = sorted(set(scopes).intersection(role_scopes)) if scopes is not None else role_scopes
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "role": role.value,
        "scopes": effective,
        "iat": now,
        "exp": now + int(ttl_seconds),
    }
    seg_h = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    seg_p = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{seg_h}.{seg_p}".encode("ascii")
    sig = _b64url_encode(_sign(signing_input, get_jwt_secret()))
    return f"{seg_h}.{seg_p}.{sig}"


def verify_token(token: str) -> Principal:
    """Verify HS256 signature (constant-time), expiration, role, and scopes."""
    parts = (token or "").split(".")
    if len(parts) != 3:
        raise AuthError(status_code=401, detail="Malformed bearer token.")
    seg_h, seg_p, seg_s = parts
    try:
        header = json.loads(_b64url_decode(seg_h).decode("utf-8"))
        if header.get("alg") != "HS256":
            raise AuthError(status_code=401, detail="Unsupported token algorithm.")
        signing_input = f"{seg_h}.{seg_p}".encode("ascii")
        expected_sig = _b64url_encode(_sign(signing_input, get_jwt_secret()))
        if not hmac.compare_digest(expected_sig, seg_s):
            raise AuthError(status_code=401, detail="Invalid token signature.")
        payload = json.loads(_b64url_decode(seg_p).decode("utf-8"))
    except AuthError:
        raise
    except Exception:
        raise AuthError(status_code=401, detail="Invalid bearer token encoding.")

    now = int(time.time())
    exp = int(payload.get("exp") or 0)
    if exp <= now:
        raise AuthError(status_code=401, detail="Bearer token has expired.")

    sub = str(payload.get("sub") or "").strip()
    if not sub:
        raise AuthError(status_code=401, detail="Bearer token missing subject.")

    try:
        role = UserRole(str(payload.get("role") or ""))
    except ValueError:
        raise AuthError(status_code=401, detail="Bearer token contains invalid role.")

    role_scopes = ROLE_SCOPE_MATRIX.get(role, set())
    claimed = set(payload.get("scopes") or [])
    effective_scopes = frozenset(role_scopes.intersection(claimed))
    return Principal(user_id=sub, role=role, scopes=effective_scopes, exp=exp, token_valid=True)


def get_current_principal(authorization: Optional[str] = Header(default=None)) -> Principal:
    """FastAPI dependency requiring a valid `Authorization: Bearer <jwt>` header."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthError(status_code=401, detail="Missing Authorization Bearer token.")
    token = authorization[7:].strip()
    if not token:
        raise AuthError(status_code=401, detail="Empty Authorization Bearer token.")
    principal = verify_token(token)
    if principal.role == UserRole.UNAUTHORIZED:
        raise HTTPException(status_code=403, detail="Unauthorized role.")
    return principal


def require_scope(scope: str) -> Callable[..., Principal]:
    """FastAPI dependency factory enforcing least-privilege scope membership."""

    def _checker(principal: Principal = Depends(get_current_principal)) -> Principal:
        if scope not in principal.scopes:
            raise HTTPException(status_code=403, detail=f"Missing required scope: {scope}")
        return principal

    return _checker
