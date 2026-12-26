from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.errors import is_unique_violation
from app.database import get_db
from app.models import Address, User, UserProfile
from app.schemas.auth import UserProfileRead
from app.schemas.users import (
    AddressCreateRequest,
    AddressPatchRequest,
    AddressRead,
    ProfilePatchRequest,
)
from app.security.dependencies import get_current_user
from app.services.order_approvals import invalidate_for_user

router = APIRouter(prefix="/api/users", tags=["users"])


def _lock_user(db: Session, user_id: UUID) -> None:
    locked_user_id = db.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if locked_user_id is None:
        raise HTTPException(status_code=404, detail="User not found.")


def _replace_default_address(
    db: Session,
    user_id: UUID,
    *,
    except_address_id: UUID | None = None,
) -> None:
    defaults = db.scalars(
        select(Address)
        .where(Address.user_id == user_id, Address.is_default.is_(True))
        .with_for_update()
    ).all()
    for address in defaults:
        if address.id != except_address_id:
            address.is_default = False
    db.flush()


@router.get("/me/profile", response_model=UserProfileRead)
def read_my_profile(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfileRead:
    profile = db.scalar(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found.")
    return UserProfileRead.model_validate(profile)


@router.patch("/me/profile", response_model=UserProfileRead)
def update_my_profile(
    request: ProfilePatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfileRead:
    profile = db.scalar(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    if profile is None:
        raise HTTPException(status_code=404, detail="Profile not found.")

    for field_name, value in request.model_dump(exclude_unset=True).items():
        setattr(profile, field_name, value)
    if request.model_fields_set:
        db.commit()
    return UserProfileRead.model_validate(profile)


@router.get("/me/addresses", response_model=list[AddressRead])
def list_my_addresses(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AddressRead]:
    addresses = db.scalars(
        select(Address)
        .where(Address.user_id == current_user.id)
        .order_by(Address.is_default.desc(), Address.created_at.desc())
    ).all()
    return [AddressRead.model_validate(address) for address in addresses]


@router.post(
    "/me/addresses",
    response_model=AddressRead,
    status_code=status.HTTP_201_CREATED,
)
def create_my_address(
    request: AddressCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AddressRead:
    if request.is_default:
        _lock_user(db, current_user.id)
        _replace_default_address(db, current_user.id)

    address = Address(
        id=uuid4(),
        user_id=current_user.id,
        **request.model_dump(),
    )
    db.add(address)
    try:
        db.flush()
        response = AddressRead.model_validate(address)
        db.commit()
    except IntegrityError as error:
        db.rollback()
        if is_unique_violation(error):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A default address already exists.",
            ) from error
        raise
    return response


@router.patch("/me/addresses/{address_id}", response_model=AddressRead)
def update_my_address(
    address_id: UUID,
    request: AddressPatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AddressRead:
    _lock_user(db, current_user.id)
    address = db.scalar(
        select(Address)
        .where(Address.id == address_id, Address.user_id == current_user.id)
        .with_for_update()
    )
    if address is None:
        raise HTTPException(status_code=404, detail="Address not found.")

    changes = request.model_dump(exclude_unset=True)
    if changes.get("is_default") is True:
        _replace_default_address(
            db,
            current_user.id,
            except_address_id=address.id,
        )
    for field_name, value in changes.items():
        setattr(address, field_name, value)
    if changes:
        try:
            db.flush()
            response = AddressRead.model_validate(address)
            db.commit()
        except IntegrityError as error:
            db.rollback()
            if is_unique_violation(error):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="A default address already exists.",
                ) from error
            raise
    else:
        response = AddressRead.model_validate(address)
    return response


@router.delete("/me/addresses/{address_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_my_address(
    address_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    _lock_user(db, current_user.id)
    address = db.scalar(
        select(Address)
        .where(Address.id == address_id, Address.user_id == current_user.id)
        .with_for_update()
    )
    if address is None:
        raise HTTPException(status_code=404, detail="Address not found.")

    db.delete(address)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
