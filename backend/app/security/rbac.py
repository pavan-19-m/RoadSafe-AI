"""Role-Based Access Control (RBAC) dependencies."""

from enum import Enum
from typing import Callable
from fastapi import Depends, Request
from sqlalchemy.orm import Session
from ..core.exceptions import UnauthorizedError, ForbiddenError
from ..core.logging import user_id_ctx
from ..db.models import User
from ..db.session import get_db
from .auth import decode_access_token


class Role(str, Enum):
    ADMIN = "ADMIN"
    ANALYST = "ANALYST"
    VIEWER = "VIEWER"


def _extract_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[7:].strip()

    cookie_token = request.cookies.get("access_token")
    if cookie_token:
        # Enforce CSRF double-submit check on state-changing requests using cookies
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            csrf_cookie = request.cookies.get("csrf_token")
            csrf_header = request.headers.get("X-CSRF-Token")
            if not csrf_cookie or not csrf_header or csrf_cookie != csrf_header:
                raise ForbiddenError("CSRF validation failed")
        return cookie_token

    raise UnauthorizedError("Missing authentication credentials")


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    token = _extract_token(request)
    payload = decode_access_token(token)
    user_id = payload.get("sub")
    user = db.query(User).filter(User.id == user_id).first()
    if not user or not user.is_active:
        raise UnauthorizedError("User account is inactive or not found")
    user_id_ctx.set(user.id)
    return user


def require_roles(*allowed_roles: Role) -> Callable:
    allowed_values = {r.value for r in allowed_roles}

    def _dependency(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_values:
            raise ForbiddenError(
                f"Role '{current_user.role}' is not authorized for this action"
            )
        return current_user

    return _dependency
