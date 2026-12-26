from decimal import Decimal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    field_validator,
)

from app.models.enums import DietType
from app.schemas.common import (
    UserProfileRead,
    _Name,
    _Tag,
    _deduplicate_tags,
    _normalize_allergen_tags,
    _normalize_phone,
)


class _EmailRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().casefold()


class SignupRequest(_EmailRequest):
    password: str = Field(min_length=8, max_length=128)
    phone: str | None = Field(default=None, max_length=32)
    first_name: _Name
    last_name: _Name | None = None
    diet_type: DietType
    dietary_preferences: list[_Tag] = Field(default_factory=list, max_length=50)
    allergens: list[_Tag] = Field(default_factory=list, max_length=50)
    city: _Name | None = None
    budget: Decimal | None = Field(
        default=None,
        gt=0,
        max_digits=12,
        decimal_places=2,
        allow_inf_nan=False,
    )

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_phone(value)

    @field_validator("dietary_preferences")
    @classmethod
    def deduplicate_tags(cls, values: list[str]) -> list[str]:
        return _deduplicate_tags(values)

    @field_validator("allergens")
    @classmethod
    def normalize_allergens(cls, values: list[str]) -> list[str]:
        return _normalize_allergen_tags(values)


class LoginRequest(_EmailRequest):
    password: str = Field(min_length=1, max_length=128)


class AuthTokenResponse(BaseModel):
    token: str


class UserRead(BaseModel):
    id: UUID
    email: EmailStr
    phone: str | None
    is_active: bool
    profile: UserProfileRead | None
