from collections.abc import Callable
from decimal import Decimal
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import Order, User
from app.schemas.catalog import RestaurantRead
from app.schemas.orders import (
    OrderDeliveryAddressRead,
    OrderItemRead,
    OrderListQuery,
    OrderListResponse,
    OrderPreviewItemRead,
    OrderPreviewRequest,
    OrderPreviewResponse,
    OrderRead,
    PlaceOrderRequest,
)
from app.security.dependencies import get_current_user
from app.services.orders import (
    EmptyCartError,
    InvalidDeliveryAddressError,
    InvalidOrderConfirmationError,
    MissingDeliveryCoordinatesError,
    MixedRestaurantCartError,
    OrderAddressNotFoundError,
    OrderDishUnavailableError,
    OrderOwnerNotFoundError,
    OrderPreview,
    OrderRestaurantUnavailableError,
    OrderServiceError,
    StaleOrderPreviewError,
    create_order_preview,
    place_order,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])
_Response = TypeVar("_Response")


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


def _order_read(order: Order) -> OrderRead:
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


def _order_options():
    return (selectinload(Order.items),)


def _order_http_error(error: OrderServiceError) -> HTTPException:
    if isinstance(error, (OrderAddressNotFoundError, OrderOwnerNotFoundError)):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Address or order owner not found.",
        )
    if isinstance(error, MissingDeliveryCoordinatesError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        )
    if isinstance(error, InvalidDeliveryAddressError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        )
    if isinstance(error, InvalidOrderConfirmationError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Order confirmation is invalid, expired, or already used.",
        )
    if isinstance(
        error,
        (
            EmptyCartError,
            MixedRestaurantCartError,
            OrderRestaurantUnavailableError,
            OrderDishUnavailableError,
        ),
    ):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        )
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Order operation could not be completed.",
    )


def _mutate_order(
    db: Session,
    operation: Callable[[], _Response],
) -> _Response:
    try:
        response = operation()
        db.commit()
    except StaleOrderPreviewError as error:
        try:
            db.commit()
        except Exception:
            db.rollback()
            raise
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
    except OrderServiceError as error:
        db.rollback()
        raise _order_http_error(error) from error
    except Exception:
        db.rollback()
        raise
    return response


def _preview_response(preview: OrderPreview) -> OrderPreviewResponse:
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
        preparation_minutes=quote.eta.preparation_minutes,
        travel_minutes=quote.eta.travel_minutes,
        eta_minutes=quote.eta.total_minutes,
        notes=preview.notes,
    )


@router.post("/preview", response_model=OrderPreviewResponse)
def preview_order(
    request: OrderPreviewRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> OrderPreviewResponse:
    def operation() -> OrderPreviewResponse:
        preview = create_order_preview(
            db,
            user_id=current_user.id,
            address_id=request.address_id,
            notes=request.notes,
        )
        return _preview_response(preview)

    return _mutate_order(db, operation)


@router.post(
    "",
    response_model=OrderRead,
    status_code=status.HTTP_201_CREATED,
)
def checkout(
    request: PlaceOrderRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> OrderRead:
    def operation() -> OrderRead:
        order = place_order(
            db,
            user_id=current_user.id,
            address_id=request.address_id,
            confirmation_token=request.confirmation_token,
            notes=request.notes,
        )
        hydrated_order = db.scalar(
            select(Order)
            .options(*_order_options())
            .where(Order.id == order.id, Order.user_id == current_user.id)
        )
        if hydrated_order is None:
            raise RuntimeError("Created order could not be reloaded.")
        return _order_read(hydrated_order)

    return _mutate_order(db, operation)


@router.get("", response_model=OrderListResponse)
def list_my_orders(
    query: Annotated[OrderListQuery, Query()],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> OrderListResponse:
    conditions = [Order.user_id == current_user.id]
    total = db.scalar(
        select(func.count()).select_from(Order).where(*conditions)
    )
    orders = db.scalars(
        select(Order)
        .options(*_order_options())
        .where(*conditions)
        .order_by(Order.created_at.desc(), Order.id.desc())
        .offset(query.offset)
        .limit(query.limit)
    ).all()
    return OrderListResponse(
        items=[_order_read(order) for order in orders],
        total=total,
        limit=query.limit,
        offset=query.offset,
    )


@router.get("/{order_id}", response_model=OrderRead)
def read_my_order(
    order_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> OrderRead:
    order = db.scalar(
        select(Order)
        .options(*_order_options())
        .where(Order.id == order_id, Order.user_id == current_user.id)
    )
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found.")
    return _order_read(order)
