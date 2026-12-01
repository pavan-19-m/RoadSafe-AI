"""Authentication, token rotation, and password reset service."""

import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.exceptions import ConflictError, ForbiddenError, NotFoundError, UnauthorizedError
from ..db.models import PasswordResetToken, RefreshToken, User
from ..security.auth import (
    create_access_token,
    create_csrf_token,
    create_refresh_token_raw,
    hash_password,
    hash_token,
    verify_password,
)
from .audit_service import log_audit_event


def authenticate_user(db: Session, email: str, password: str, ip: Optional[str] = None) -> Tuple[User, str, str, str]:
    user = db.query(User).filter(User.email == email.lower().strip()).first()
    if not user or not verify_password(password, user.password_hash):
        raise UnauthorizedError("Invalid email or password")
    if not user.is_active:
        raise ForbiddenError("Account is disabled")

    user.last_login = datetime.now(timezone.utc)
    access_token = create_access_token(user.id, user.role, user.email)
    raw_refresh = create_refresh_token_raw()
    csrf = create_csrf_token()

    settings = get_settings()
    rt = RefreshToken(
        user_id=user.id,
        token_hash=hash_token(raw_refresh),
        expires_at=datetime.now(timezone.utc) + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
    )
    db.add(rt)
    db.commit()
    db.refresh(user)
    log_audit_event(db, "AUTH_LOGIN", "user", user_id=user.id, resource_id=user.id, ip_address=ip)
    return user, access_token, raw_refresh, csrf


def register_user(db: Session, email: str, full_name: str, password: str, role: str = "VIEWER") -> User:
    clean_email = email.lower().strip()
    if db.query(User).filter(User.email == clean_email).first():
        raise ConflictError("An account with this email already exists")

    user = User(
        email=clean_email,
        full_name=full_name.strip(),
        password_hash=hash_password(password),
        role=role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    log_audit_event(db, "USER_REGISTER", "user", user_id=user.id, resource_id=user.id, details={"role": role})
    return user


def rotate_refresh_token(db: Session, raw_refresh: str) -> Tuple[User, str, str, str]:
    thash = hash_token(raw_refresh)
    rt = db.query(RefreshToken).filter(RefreshToken.token_hash == thash).first()
    if not rt or rt.revoked:
        raise UnauthorizedError("Refresh token invalid or revoked")

    exp = rt.expires_at
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        raise UnauthorizedError("Refresh token expired")

    user = db.query(User).filter(User.id == rt.user_id).first()
    if not user or not user.is_active:
        raise UnauthorizedError("User inactive or missing")

    rt.revoked = True
    new_raw = create_refresh_token_raw()
    settings = get_settings()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=hash_token(new_raw),
            expires_at=datetime.now(timezone.utc) + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
        )
    )
    db.commit()
    return user, create_access_token(user.id, user.role, user.email), new_raw, create_csrf_token()


def revoke_refresh_token(db: Session, raw_refresh: Optional[str]) -> None:
    if not raw_refresh:
        return
    rt = db.query(RefreshToken).filter(RefreshToken.token_hash == hash_token(raw_refresh)).first()
    if rt:
        rt.revoked = True
        db.commit()


def create_password_reset(db: Session, email: str) -> Optional[str]:
    user = db.query(User).filter(User.email == email.lower().strip()).first()
    if not user:
        return None
    raw_token = secrets.token_urlsafe(32)
    db.add(
        PasswordResetToken(
            user_id=user.id,
            token_hash=hash_token(raw_token),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    )
    db.commit()
    log_audit_event(db, "PASSWORD_RESET_REQUEST", "user", user_id=user.id, resource_id=user.id)
    return raw_token


def complete_password_reset(db: Session, raw_token: str, new_password: str) -> None:
    rec = db.query(PasswordResetToken).filter(PasswordResetToken.token_hash == hash_token(raw_token)).first()
    if not rec or rec.used:
        raise UnauthorizedError("Reset token is invalid or already used")
    exp = rec.expires_at
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp < datetime.now(timezone.utc):
        raise UnauthorizedError("Reset token expired")

    user = db.query(User).filter(User.id == rec.user_id).first()
    if not user:
        raise NotFoundError("User not found")
    user.password_hash = hash_password(new_password)
    rec.used = True
    db.commit()
    log_audit_event(db, "PASSWORD_RESET_COMPLETE", "user", user_id=user.id, resource_id=user.id)
