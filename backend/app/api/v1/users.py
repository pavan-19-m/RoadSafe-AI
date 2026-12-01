"""Admin user management routes (/api/v1/users)."""

from typing import List
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ...core.exceptions import NotFoundError
from ...db.models import User
from ...db.session import get_db
from ...schemas import UserCreateRequest, UserOut, UserUpdateRequest
from ...security.rbac import Role, require_roles
from ...services.audit_service import log_audit_event
from ...services.auth_service import register_user

router = APIRouter(prefix="/users", tags=["Users"])


@router.get("", response_model=List[UserOut])
def list_users(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(Role.ADMIN)),
):
    users = db.query(User).order_by(User.created_at.desc()).offset(offset).limit(limit).all()
    return [UserOut.model_validate(u) for u in users]


@router.get("/{user_id}", response_model=UserOut)
def get_user(
    user_id: str,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(Role.ADMIN)),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise NotFoundError("User not found")
    return UserOut.model_validate(u)


@router.post("", response_model=UserOut, status_code=201)
def create_user(
    payload: UserCreateRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles(Role.ADMIN)),
):
    u = register_user(db, payload.email, payload.full_name, payload.password, role=payload.role)
    log_audit_event(db, "ADMIN_CREATE_USER", "user", user_id=admin.id, resource_id=u.id)
    return UserOut.model_validate(u)


@router.patch("/{user_id}", response_model=UserOut)
def update_user(
    user_id: str,
    payload: UserUpdateRequest,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles(Role.ADMIN)),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise NotFoundError("User not found")
    if payload.full_name is not None:
        u.full_name = payload.full_name
    if payload.role is not None:
        u.role = payload.role
    if payload.is_active is not None:
        u.is_active = payload.is_active
    db.commit()
    db.refresh(u)
    log_audit_event(db, "ADMIN_UPDATE_USER", "user", user_id=admin.id, resource_id=u.id)
    return UserOut.model_validate(u)


@router.delete("/{user_id}")
def delete_user(
    user_id: str,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles(Role.ADMIN)),
):
    u = db.query(User).filter(User.id == user_id).first()
    if not u:
        raise NotFoundError("User not found")
    db.delete(u)
    db.commit()
    log_audit_event(db, "ADMIN_DELETE_USER", "user", user_id=admin.id, resource_id=user_id)
    return {"message": "User deleted"}
