from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.api.errors import is_unique_violation
from app.models import User, UserProfile
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    SignupRequest,
    UserProfileRead,
    UserRead,
)
from app.security.dependencies import get_current_user
from app.security.passwords import hash_password, verify_password
from app.security.rate_limits import enforce_login_rate_limit
from app.security.tokens import create_access_token

router = APIRouter(prefix="/api/auth", tags=["authentication"])
_DUMMY_PASSWORD_HASH = hash_password("not-a-real-user-password")


def _user_response(user: User, profile: UserProfile | None) -> UserRead:
    return UserRead(
        id=user.id,
        email=user.email,
        phone=user.phone,
        is_active=user.is_active,
        profile=UserProfileRead.model_validate(profile) if profile is not None else None,
    )


@router.post(
    "/signup",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
)
def signup(request: SignupRequest, db: Session = Depends(get_db)) -> UserRead:
    duplicate_conditions = [User.email == request.email]
    if request.phone is not None:
        duplicate_conditions.append(User.phone == request.phone)

    user_id = uuid4()
    user = User(
        id=user_id,
        email=request.email,
        phone=request.phone,
        password_hash=hash_password(request.password),
        is_active=True,
    )
    profile = UserProfile(
        id=uuid4(),
        user_id=user_id,
        first_name=request.first_name,
        last_name=request.last_name,
        diet_type=request.diet_type,
        dietary_preferences=request.dietary_preferences,
        allergens=request.allergens,
        city=request.city,
        budget=request.budget,
    )

    try:
        with db.begin():
            duplicate_user_id = db.scalar(
                select(User.id).where(or_(*duplicate_conditions))
            )
            if duplicate_user_id is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Email or phone is already registered.",
                )
            db.add(user)
            db.add(profile)
            db.flush()
    except IntegrityError as error:
        db.rollback()
        if is_unique_violation(error):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email or phone is already registered.",
            ) from error
        raise

    return _user_response(user, profile)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    dependencies=[Depends(enforce_login_rate_limit)],
)
def login(request: LoginRequest, db: Session = Depends(get_db)) -> AuthTokenResponse:
    user = db.scalar(select(User).where(User.email == request.email))
    password_hash = (
        user.password_hash
        if user is not None and user.is_active
        else _DUMMY_PASSWORD_HASH
    )
    password_is_valid = verify_password(request.password, password_hash)
    if user is None or not user.is_active or not password_is_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthTokenResponse(token=create_access_token(user.id))


@router.get("/me", response_model=UserRead)
def read_current_account(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserRead:
    profile = db.scalar(
        select(UserProfile).where(UserProfile.user_id == current_user.id)
    )
    return _user_response(current_user, profile)
