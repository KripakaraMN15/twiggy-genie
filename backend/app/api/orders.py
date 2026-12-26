from collections.abc import Callable
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.database import get_db
from app.models import Order, User
from app.schemas.orders import (
    OrderListQuery,
    OrderListResponse,
    OrderPreviewRequest,
    OrderPreviewResponse,
    OrderRead,
    PlaceOrderRequest,
)
from app.security.dependencies import get_current_user
from app.services.orders import (
    EmptyCartError,
    HighValueConfirmationRequiredError,
    InvalidDeliveryAddressError,
    InvalidOrderConfirmationError,
    MissingDeliveryCoordinatesError,
    MixedRestaurantCartError,
    OrderAddressNotFoundError,
    OrderGuardrailPolicyError,
    OrderDishUnavailableError,
    OrderNotFoundError,
    OrderOwnerNotFoundError,
    OrderRestaurantUnavailableError,
    OrderServiceError,
    StaleOrderPreviewError,
    create_order_preview,
    place_order,
)
from app.services.order_queries import (
    get_user_order_read,
    order_to_read,
    preview_to_read,
)

router = APIRouter(prefix="/api/orders", tags=["orders"])
_Response = TypeVar("_Response")


def _order_options():
    return (selectinload(Order.items),)


def _order_http_error(error: OrderServiceError) -> HTTPException:
    if isinstance(error, OrderNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Order not found.",
        )
    if isinstance(
        error,
        (
            OrderAddressNotFoundError,
            OrderOwnerNotFoundError,
        ),
    ):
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
    if isinstance(error, OrderGuardrailPolicyError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        )
    if isinstance(error, HighValueConfirmationRequiredError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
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
        return preview_to_read(preview)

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
        return get_user_order_read(
            db,
            user_id=current_user.id,
            order_id=order.id,
        )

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
        items=[order_to_read(order) for order in orders],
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
    try:
        return get_user_order_read(
            db,
            user_id=current_user.id,
            order_id=order_id,
        )
    except OrderNotFoundError:
        raise HTTPException(status_code=404, detail="Order not found.")
