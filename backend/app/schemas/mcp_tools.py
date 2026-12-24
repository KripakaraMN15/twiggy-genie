from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.cart import CartResponse
from app.schemas.catalog import (
    RestaurantListResponse,
    RestaurantMenuResponse,
)
from app.schemas.orders import (
    OrderConfirmationToken,
    OrderNotes,
    OrderPreviewResponse,
    OrderRead,
)

CatalogText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
Allergen = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
]
RestaurantId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=4,
        max_length=4,
        pattern=r"^[A-Za-z0-9]{4}$",
    ),
]
DishId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=5,
        max_length=5,
        pattern=r"^[A-Za-z0-9]{5}$",
    ),
]
Rating = Annotated[
    Decimal,
    Field(ge=0, le=5, allow_inf_nan=False),
]
Price = Annotated[
    Decimal,
    Field(ge=0, max_digits=10, decimal_places=2, allow_inf_nan=False),
]
PageLimit = Annotated[int, Field(strict=True, ge=1, le=50)]
PageOffset = Annotated[int, Field(strict=True, ge=0)]
VegType = Literal["veg", "egg", "nonveg"]


class SearchRestaurantsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: CatalogText | None = None
    cuisine: CatalogText | None = None
    min_rating: Rating | None = None
    price_band: int | None = Field(default=None, strict=True, ge=1, le=4)
    available: bool | None = None
    limit: PageLimit = 10
    offset: PageOffset = 0


class GetMenuInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: RestaurantId
    veg_type: VegType | None = None
    jain_friendly: bool | None = None
    exclude_allergens: list[Allergen] = Field(default_factory=list, max_length=50)
    max_price: Price | None = None
    min_rating: Rating | None = None
    available: bool = True
    limit: PageLimit = 10
    offset: PageOffset = 0


class AddToCartInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: DishId
    quantity: Annotated[int, Field(strict=True, ge=1, le=99)]


class PreviewOrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address_id: UUID
    notes: OrderNotes | None = None


class PlaceOrderInput(PreviewOrderInput):
    confirmation_token: OrderConfirmationToken


class TrackOrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: UUID


class CancelOrderInput(TrackOrderInput):
    pass


SearchRestaurantsOutput = RestaurantListResponse
GetMenuOutput = RestaurantMenuResponse
AddToCartOutput = CartResponse
ViewCartOutput = CartResponse
PreviewOrderOutput = OrderPreviewResponse
PlaceOrderOutput = OrderRead
TrackOrderOutput = OrderRead
CancelOrderOutput = OrderRead
