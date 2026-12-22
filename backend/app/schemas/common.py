import re
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from app.models.enums import DietType

_Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
_Tag = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]


class UserProfileRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    first_name: str
    last_name: str | None
    diet_type: DietType
    dietary_preferences: list[str]
    allergens: list[str]
    city: str | None
    budget: Decimal | None


def _normalize_phone(value: str) -> str:
    candidate = value.strip()
    if re.fullmatch(r"\+?[0-9\s().-]+", candidate) is None:
        raise ValueError("Phone must contain only digits and common separators.")
    normalized = re.sub(r"[\s().-]", "", candidate)
    digits = normalized[1:] if normalized.startswith("+") else normalized
    if not 7 <= len(digits) <= 15 or not digits.isdigit():
        raise ValueError("Phone must contain 7 to 15 digits and an optional leading '+'.")
    return normalized


def _deduplicate_tags(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(value)
    return unique
