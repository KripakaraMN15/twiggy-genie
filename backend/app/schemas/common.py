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


def _normalize_allergen_tags(values: list[str]) -> list[str]:
    """Canonicalize recognized allergen values and drop duplicates.

    Recognized aliases (e.g. ``"Peanuts"``) are persisted canonically
    (``"peanut"``) so stored profile restrictions stay comparable to dish
    metadata. Unrecognized values are preserved verbatim — they are never
    silently dropped; the guardrails fail closed on them later. Unrelated
    dietary-preference tags are not touched by this helper.
    """
    # Deferred import keeps the schema layer importable regardless of
    # service-module import order.
    from app.services.guardrails import is_known_allergen, normalize_allergen

    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        normalized = normalize_allergen(value)
        canonical = normalized if is_known_allergen(normalized) else value.strip()
        key = canonical.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(canonical)
    return unique
