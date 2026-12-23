from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

_CatalogText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
_Allergen = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
_VegType = Literal["veg", "egg", "nonveg"]


class _PageQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class RestaurantListQuery(_PageQuery):
    city: _CatalogText | None = None
    cuisine: _CatalogText | None = None
    min_rating: Decimal | None = Field(default=None, ge=0, le=5, allow_inf_nan=False)
    price_band: int | None = Field(default=None, ge=1, le=4)
    available: bool | None = Field(
        default=None,
        description="Filter active restaurants by whether they are open.",
    )


class RestaurantMenuQuery(_PageQuery):
    veg_type: _VegType | None = None
    jain_friendly: bool | None = None
    exclude_allergens: list[_Allergen] = Field(default_factory=list, max_length=50)
    max_price: Decimal | None = Field(
        default=None,
        ge=0,
        max_digits=10,
        decimal_places=2,
        allow_inf_nan=False,
    )
    min_rating: Decimal | None = Field(default=None, ge=0, le=5, allow_inf_nan=False)
    available: bool = True


class RestaurantRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    description: str | None
    cuisine: str | None
    address: str | None
    city: str | None
    lat: Decimal
    lng: Decimal
    rating: Decimal | None
    open_hours: str
    is_open: bool
    price_band: int


class RestaurantListResponse(BaseModel):
    items: list[RestaurantRead]
    total: int
    limit: int
    offset: int


class DishRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    restaurant_id: str
    name: str
    description: str | None
    category: str | None
    price: Decimal
    veg_type: _VegType
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    prep_minutes: int
    rating: Decimal
    is_vegetarian: bool
    is_available: bool


class RestaurantMenuResponse(BaseModel):
    items: list[DishRead]
    total: int
    limit: int
    offset: int
