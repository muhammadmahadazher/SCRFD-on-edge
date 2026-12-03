"""Argon2id authentication, expiring server-side sessions, CSRF protection, and RBAC."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Any

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import HTTPException, Request, status

from .db import Database

SESSION_COOKIE_NAME = "scrfd_session"
CSRF_HEADER_NAME = "X-CSRF-Token"

_PASSWORD_HASHER = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)


def hash_password(password: str) -> str:
    if not password or len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AuthenticatedSession:
    user_id: int
    username: str
    role: str
    csrf_token: str
    token_hash: str
    expires_at: str


class AuthManager:
    """Manages Argon2id login, server-side expiring sessions, and CSRF verification."""

    def __init__(self, db: Database, *, session_ttl_seconds: int = 8 * 3600) -> None:
        self.db = db
        self.session_ttl_seconds = max(60, int(session_ttl_seconds))

    def bootstrap_admin(self, username: str, password: str, *, allow_reset: bool = False) -> dict[str, Any]:
        existing = self.db.get_user_by_username(username)
        pw_hash = hash_password(password)
        if existing is not None:
            if not allow_reset:
                raise ValueError(f"User {username!r} already exists (pass allow_reset=True to reset password).")
            self.db.update_user_password(username, pw_hash)
            return self.db.get_user_by_username(username)  # type: ignore[return-value]
        return self.db.create_user(username=username, password_hash=pw_hash, role="admin")

    def create_user(self, username: str, password: str, role: str) -> dict[str, Any]:
        pw_hash = hash_password(password)
        return self.db.create_user(username=username, password_hash=pw_hash, role=role)

    def authenticate_and_create_session(self, username: str, password: str) -> tuple[str, AuthenticatedSession] | None:
        user = self.db.get_user_by_username(username)
        if not user or not user["is_active"]:
            return None
        if not verify_password(user["password_hash"], password):
            return None
        if _PASSWORD_HASHER.check_needs_rehash(user["password_hash"]):
            self.db.update_user_password(user["username"], hash_password(password))

        raw_token = secrets.token_urlsafe(32)
        token_hash = hash_session_token(raw_token)
        csrf_token = secrets.token_urlsafe(32)
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=self.session_ttl_seconds)).isoformat()
        self.db.create_session(token_hash=token_hash, user_id=int(user["id"]), csrf_token=csrf_token, expires_at=expires_at)
        session = AuthenticatedSession(
            user_id=int(user["id"]),
            username=str(user["username"]),
            role=str(user["role"]),
            csrf_token=csrf_token,
            token_hash=token_hash,
            expires_at=expires_at,
        )
        return raw_token, session

    def get_session_from_request(self, request: Request) -> AuthenticatedSession | None:
        raw_token = request.cookies.get(SESSION_COOKIE_NAME)
        if not raw_token:
            return None
        rec = self.db.get_session(hash_session_token(raw_token))
        if not rec:
            return None
        return AuthenticatedSession(
            user_id=int(rec["user_id"]),
            username=str(rec["username"]),
            role=str(rec["role"]),
            csrf_token=str(rec["csrf_token"]),
            token_hash=str(rec["token_hash"]),
            expires_at=str(rec["expires_at"]),
        )

    def logout_request(self, request: Request) -> None:
        raw_token = request.cookies.get(SESSION_COOKIE_NAME)
        if raw_token:
            self.db.delete_session(hash_session_token(raw_token))

    def require_session(self, request: Request) -> AuthenticatedSession:
        sess = self.get_session_from_request(request)
        if sess is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
        return sess

    def require_csrf(self, request: Request, sess: AuthenticatedSession) -> None:
        provided = request.headers.get(CSRF_HEADER_NAME, "")
        if not provided or not hmac.compare_digest(provided, sess.csrf_token):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid or missing CSRF token.")

    def require_role(self, request: Request, allowed_roles: tuple[str, ...], *, check_csrf: bool = False) -> AuthenticatedSession:
        sess = self.require_session(request)
        if check_csrf:
            self.require_csrf(request, sess)
        if sess.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role {sess.role!r} is not permitted for this action.",
            )
        return sess
