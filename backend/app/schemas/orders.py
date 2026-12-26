from datetime import datetime
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.enums import OrderStatus
from app.schemas.catalog import RestaurantRead

OrderNotes = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
]
OrderConfirmationToken = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=32,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    ),
]


class OrderPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address_id: UUID
    notes: OrderNotes | None = None


class PlaceOrderRequest(OrderPreviewRequest):
    confirmation_token: OrderConfirmationToken


class OrderDeliveryAddressRead(BaseModel):
    address_id: UUID
    recipient_name: str | None
    phone: str | None
    address_line_1: str | None
    address_line_2: str | None
    city: str | None
    state: str | None
    postal_code: str | None
    country: str | None
    delivery_instructions: str | None
    latitude: Decimal | None
    longitude: Decimal | None


class OrderPreviewItemRead(BaseModel):
    cart_item_id: UUID
    dish_id: str
    dish_name: str
    quantity: int
    unit_price: Decimal
    line_total: Decimal


class OrderPreviewResponse(BaseModel):
    confirmation_token: str
    expires_at: datetime
    restaurant: RestaurantRead
    delivery_address: OrderDeliveryAddressRead
    items: list[OrderPreviewItemRead]
    subtotal: Decimal
    total: Decimal
    requires_high_value_confirmation: bool
    preparation_minutes: int
    travel_minutes: int
    eta_minutes: int
    notes: str | None


class OrderItemRead(BaseModel):
    id: UUID
    dish_id: str
    dish_name: str
    quantity: int
    unit_price: Decimal
    line_total: Decimal


class OrderRead(BaseModel):
    id: UUID
    status: OrderStatus
    restaurant: RestaurantRead
    delivery_address: OrderDeliveryAddressRead
    items: list[OrderItemRead]
    subtotal: Decimal
    total_amount: Decimal
    eta_minutes: int | None
    notes: str | None
    created_at: datetime
    updated_at: datetime
    accepted_at: datetime | None
    preparing_at: datetime | None
    out_for_delivery_at: datetime | None
    delivered_at: datetime | None
    cancelled_at: datetime | None


class OrderListQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class OrderListResponse(BaseModel):
    items: list[OrderRead]
    total: int
    limit: int
    offset: int
