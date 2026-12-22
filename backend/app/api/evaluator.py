import secrets
from uuid import uuid4

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User, UserProfile
from app.schemas.evaluator import EvaluatorTokenRequest, EvaluatorTokenResponse
from app.security.passwords import hash_password
from app.security.tokens import create_access_token, get_jwt_settings

router = APIRouter(prefix="/api/eval", tags=["evaluation"])


@router.post("/token", response_model=EvaluatorTokenResponse)
def create_evaluator_token(
    request: EvaluatorTokenRequest,
    db: Session = Depends(get_db),
) -> EvaluatorTokenResponse:
    get_jwt_settings()
    user_id = uuid4()
    user = User(
        id=user_id,
        email=f"eval+{user_id.hex}@twiggy-genie.invalid",
        password_hash=hash_password(secrets.token_urlsafe(32)),
        is_active=True,
    )
    profile = UserProfile(
        user_id=user_id,
        first_name="Evaluator",
        diet_type=request.diet,
        dietary_preferences=[],
        allergens=request.allergens,
        city=request.city,
        budget=request.budget,
    )

    with db.begin():
        db.add(user)
        db.add(profile)

    return EvaluatorTokenResponse(token=create_access_token(user.id))
