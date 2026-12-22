from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.models.enums import DietType

_ALLERGEN = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
_CITIES = {
    "bengaluru": "Bengaluru",
    "chennai": "Chennai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "mumbai": "Mumbai",
    "pune": "Pune",
}


class EvaluatorTokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diet: DietType
    allergens: list[_ALLERGEN] = Field(max_length=50)
    city: str
    budget: Decimal = Field(gt=0, max_digits=12, decimal_places=2, allow_inf_nan=False)

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:
        normalized = value.strip().casefold()
        if normalized not in _CITIES:
            raise ValueError("City must be one of the supported dataset cities.")
        return _CITIES[normalized]

    @field_validator("allergens")
    @classmethod
    def remove_duplicate_allergens(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        unique: list[str] = []
        for value in values:
            key = value.casefold()
            if key not in seen:
                seen.add(key)
                unique.append(value)
        return unique


class EvaluatorTokenResponse(BaseModel):
    token: str
