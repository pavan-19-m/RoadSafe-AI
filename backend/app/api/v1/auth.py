"""Authentication routes (/api/v1/auth)."""

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.orm import Session

from ...core.config import get_settings
from ...core.exceptions import ForbiddenError, UnauthorizedError
from ...db.models import User
from ...db.session import get_db
from ...schemas import (
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    UserOut,
)
from ...security.rate_limit import rate_limit_dependency
from ...security.rbac import get_current_user
from ...services.auth_service import (
    authenticate_user,
    complete_password_reset,
    create_password_reset,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _set_auth_cookies(response: Response, access: str, refresh: str, csrf: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key="access_token",
        value=access,
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )
    response.set_cookie(
        key="refresh_token",
        value=refresh,
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )
    response.set_cookie(
        key="csrf_token",
        value=csrf,
        httponly=False,
        secure=settings.COOKIE_SECURE,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    _: None = Depends(rate_limit_dependency("auth", get_settings().RATE_LIMIT_AUTH_PER_MIN)),
):
    ip = request.client.host if request.client else None
    user, access, refresh, csrf = authenticate_user(db, payload.email, payload.password, ip=ip)
    _set_auth_cookies(response, access, refresh, csrf)
    return TokenResponse(access_token=access, csrf_token=csrf, user=UserOut.model_validate(user))


@router.post("/register", response_model=UserOut, status_code=201)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
    _: None = Depends(rate_limit_dependency("auth", get_settings().RATE_LIMIT_AUTH_PER_MIN)),
):
    if not get_settings().ALLOW_REGISTRATION:
        raise ForbiddenError("Public registration is disabled")
    user = register_user(db, payload.email, payload.full_name, payload.password, role="VIEWER")
    return UserOut.model_validate(user)


@router.post("/refresh", response_model=TokenResponse)
def refresh_session(request: Request, response: Response, db: Session = Depends(get_db)):
    raw_refresh = request.cookies.get("refresh_token")
    if not raw_refresh:
        raise UnauthorizedError("Missing refresh token")
    user, access, new_refresh, csrf = rotate_refresh_token(db, raw_refresh)
    _set_auth_cookies(response, access, new_refresh, csrf)
    return TokenResponse(access_token=access, csrf_token=csrf, user=UserOut.model_validate(user))


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    revoke_refresh_token(db, request.cookies.get("refresh_token"))
    response.delete_cookie("access_token")
    response.delete_cookie("refresh_token")
    response.delete_cookie("csrf_token")
    return {"message": "Logged out"}


@router.post("/forgot-password")
def forgot_password(
    payload: ForgotPasswordRequest,
    db: Session = Depends(get_db),
    _: None = Depends(rate_limit_dependency("auth", get_settings().RATE_LIMIT_AUTH_PER_MIN)),
):
    token = create_password_reset(db, payload.email)
    resp = {"message": "If an account exists for that email, a password reset token has been issued."}
    if get_settings().APP_ENV == "development" and token:
        resp["dev_reset_token"] = token
    return resp


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest, db: Session = Depends(get_db)):
    complete_password_reset(db, payload.token, payload.new_password)
    return {"message": "Password updated successfully"}


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    return UserOut.model_validate(current_user)
