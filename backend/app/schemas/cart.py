from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.schemas.catalog import RestaurantRead

_DishId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=5,
        max_length=5,
        pattern=r"^[A-Za-z0-9]{5}$",
    ),
]


class AddCartItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dish_id: _DishId
    quantity: int = Field(default=1, strict=True, ge=1, le=99)


class UpdateCartItemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantity: int = Field(strict=True, ge=1, le=99)


class CartItemRead(BaseModel):
    item_id: UUID
    dish_id: str
    dish_name: str
    quantity: int = Field(ge=1)
    unit_price: Decimal
    line_total: Decimal


class CartResponse(BaseModel):
    cart_id: UUID | None
    restaurant: RestaurantRead | None
    items: list[CartItemRead]
    subtotal: Decimal
    item_count: int = Field(ge=0, description="Total quantity across all cart items.")
