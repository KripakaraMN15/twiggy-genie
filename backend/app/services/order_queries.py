from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models import Order
from app.schemas.catalog import RestaurantRead
from app.schemas.orders import (
    OrderDeliveryAddressRead,
    OrderItemRead,
    OrderPreviewItemRead,
    OrderPreviewResponse,
    OrderRead,
)
from app.services.orders import OrderNotFoundError, OrderPreview
from app.services.guardrails import requires_high_value_confirmation


def order_to_read(order: Order) -> OrderRead:
    items = sorted(order.items, key=lambda item: (item.dish_name, item.dish_id))
    item_reads = [
        OrderItemRead(
            id=item.id,
            dish_id=item.dish_id,
            dish_name=item.dish_name,
            quantity=item.quantity,
            unit_price=item.unit_price,
            line_total=item.unit_price * item.quantity,
        )
        for item in items
    ]
    subtotal = sum(
        (item.unit_price * item.quantity for item in items),
        start=Decimal("0.00"),
    )
    return OrderRead(
        id=order.id,
        status=order.status,
        restaurant=_restaurant_read(order),
        delivery_address=_delivery_address_read(order),
        items=item_reads,
        subtotal=subtotal,
        total_amount=order.total_amount,
        eta_minutes=order.eta_minutes,
        notes=order.notes,
        created_at=order.created_at,
        updated_at=order.updated_at,
        accepted_at=order.accepted_at,
        preparing_at=order.preparing_at,
        out_for_delivery_at=order.out_for_delivery_at,
        delivered_at=order.delivered_at,
        cancelled_at=order.cancelled_at,
    )


def preview_to_read(preview: OrderPreview) -> OrderPreviewResponse:
    quote = preview.quote
    return OrderPreviewResponse(
        confirmation_token=preview.confirmation_token,
        expires_at=preview.expires_at,
        restaurant=RestaurantRead.model_validate(quote.restaurant),
        delivery_address=OrderDeliveryAddressRead(
            address_id=quote.address.id,
            recipient_name=quote.address.recipient_name,
            phone=quote.address.phone,
            address_line_1=quote.address.address_line_1,
            address_line_2=quote.address.address_line_2,
            city=quote.address.city,
            state=quote.address.state,
            postal_code=quote.address.postal_code,
            country=quote.address.country,
            delivery_instructions=quote.address.delivery_instructions,
            latitude=quote.address.latitude,
            longitude=quote.address.longitude,
        ),
        items=[
            OrderPreviewItemRead(
                cart_item_id=line.cart_item.id,
                dish_id=line.dish.id,
                dish_name=line.dish.name,
                quantity=line.quantity,
                unit_price=line.unit_price,
                line_total=line.line_total,
            )
            for line in quote.lines
        ],
        subtotal=quote.subtotal,
        total=quote.subtotal,
        requires_high_value_confirmation=requires_high_value_confirmation(
            quote.subtotal
        ),
        preparation_minutes=quote.eta.preparation_minutes,
        travel_minutes=quote.eta.travel_minutes,
        eta_minutes=quote.eta.total_minutes,
        notes=preview.notes,
    )


def get_user_order(
    session: Session,
    *,
    user_id: UUID,
    order_id: UUID,
) -> Order:
    order = session.scalar(
        select(Order)
        .options(selectinload(Order.items))
        .where(Order.id == order_id, Order.user_id == user_id)
    )
    if order is None:
        raise OrderNotFoundError("Order not found.")
    return order


def get_user_order_read(
    session: Session,
    *,
    user_id: UUID,
    order_id: UUID,
) -> OrderRead:
    return order_to_read(
        get_user_order(session, user_id=user_id, order_id=order_id)
    )


def _delivery_address_read(order: Order) -> OrderDeliveryAddressRead:
    return OrderDeliveryAddressRead(
        address_id=order.address_id,
        recipient_name=order.delivery_recipient_name,
        phone=order.delivery_phone,
        address_line_1=order.delivery_address_line_1,
        address_line_2=order.delivery_address_line_2,
        city=order.delivery_city,
        state=order.delivery_state,
        postal_code=order.delivery_postal_code,
        country=order.delivery_country,
        delivery_instructions=order.delivery_instructions,
        latitude=order.delivery_latitude,
        longitude=order.delivery_longitude,
    )


def _restaurant_read(order: Order) -> RestaurantRead:
    return RestaurantRead(
        id=order.restaurant_id,
        name=order.restaurant_name,
        description=order.restaurant_description,
        cuisine=order.restaurant_cuisine,
        address=order.restaurant_address,
        city=order.restaurant_city,
        lat=order.restaurant_latitude,
        lng=order.restaurant_longitude,
        rating=order.restaurant_rating,
        open_hours=order.restaurant_open_hours,
        is_open=order.restaurant_is_open,
        price_band=order.restaurant_price_band,
    )
