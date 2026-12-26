from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.models.enums import DietType
from app.schemas.common import (
    _Name,
    _Tag,
    _deduplicate_tags,
    _normalize_allergen_tags,
    _normalize_phone,
)

_AddressLine = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
]
_ShortText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
_AddressLabel = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=50),
]


def _validate_coordinate_pair(
    supplied_fields: set[str],
    latitude: Decimal | None,
    longitude: Decimal | None,
) -> None:
    coordinate_fields = {"latitude", "longitude"}
    supplied_coordinates = coordinate_fields & supplied_fields
    if supplied_coordinates and supplied_coordinates != coordinate_fields:
        raise ValueError("latitude and longitude must be supplied together.")
    if (latitude is None) != (longitude is None):
        raise ValueError("latitude and longitude must both be set or both be null.")


class ProfilePatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_name: _Name | None = None
    last_name: _Name | None = None
    diet_type: DietType | None = None
    dietary_preferences: list[_Tag] | None = Field(default=None, max_length=50)
    allergens: list[_Tag] | None = Field(default=None, max_length=50)
    city: _ShortText | None = None
    budget: Decimal | None = Field(
        default=None,
        gt=0,
        max_digits=12,
        decimal_places=2,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def reject_null_for_required_fields(self) -> "ProfilePatchRequest":
        required_fields = {"first_name", "diet_type", "dietary_preferences", "allergens"}
        for field_name in required_fields & self.model_fields_set:
            if getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        return self

    @field_validator("dietary_preferences")
    @classmethod
    def deduplicate_tags(cls, values: list[str] | None) -> list[str] | None:
        return None if values is None else _deduplicate_tags(values)

    @field_validator("allergens")
    @classmethod
    def normalize_allergens(cls, values: list[str] | None) -> list[str] | None:
        return None if values is None else _normalize_allergen_tags(values)


class AddressCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: _AddressLabel | None = None
    recipient_name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
    ]
    phone: Annotated[str, StringConstraints(max_length=32)]
    address_line_1: _AddressLine
    address_line_2: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
    ] | None = None
    city: _ShortText
    state: _ShortText
    postal_code: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=20),
    ]
    country: _ShortText = "India"
    delivery_instructions: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    ] | None = None
    latitude: Decimal | None = Field(
        default=None,
        ge=-90,
        le=90,
        max_digits=9,
        decimal_places=6,
        allow_inf_nan=False,
    )
    longitude: Decimal | None = Field(
        default=None,
        ge=-180,
        le=180,
        max_digits=9,
        decimal_places=6,
        allow_inf_nan=False,
    )
    is_default: bool = False

    @model_validator(mode="after")
    def validate_coordinates(self) -> "AddressCreateRequest":
        _validate_coordinate_pair(
            self.model_fields_set,
            self.latitude,
            self.longitude,
        )
        return self

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, value: str) -> str:
        return _normalize_phone(value)


class AddressPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: _AddressLabel | None = None
    recipient_name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=200),
    ] | None = None
    phone: Annotated[str, StringConstraints(max_length=32)] | None = None
    address_line_1: _AddressLine | None = None
    address_line_2: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
    ] | None = None
    city: _ShortText | None = None
    state: _ShortText | None = None
    postal_code: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=20),
    ] | None = None
    country: _ShortText | None = None
    delivery_instructions: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    ] | None = None
    latitude: Decimal | None = Field(
        default=None,
        ge=-90,
        le=90,
        max_digits=9,
        decimal_places=6,
        allow_inf_nan=False,
    )
    longitude: Decimal | None = Field(
        default=None,
        ge=-180,
        le=180,
        max_digits=9,
        decimal_places=6,
        allow_inf_nan=False,
    )
    is_default: bool | None = None

    @model_validator(mode="after")
    def reject_null_for_required_fields(self) -> "AddressPatchRequest":
        required_fields = {
            "recipient_name",
            "phone",
            "address_line_1",
            "city",
            "state",
            "postal_code",
            "country",
            "is_default",
        }
        for field_name in required_fields & self.model_fields_set:
            if getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null.")
        _validate_coordinate_pair(
            self.model_fields_set,
            self.latitude,
            self.longitude,
        )
        return self

    @field_validator("phone")
    @classmethod
    def normalize_phone(cls, value: str | None) -> str | None:
        return None if value is None else _normalize_phone(value)


class AddressRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    label: str | None
    recipient_name: str
    phone: str
    address_line_1: str
    address_line_2: str | None
    city: str
    state: str
    postal_code: str
    country: str
    delivery_instructions: str | None
    latitude: Decimal | None
    longitude: Decimal | None
    is_default: bool


