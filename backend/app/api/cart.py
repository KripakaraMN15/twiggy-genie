from collections.abc import Callable
from decimal import Decimal
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Cart, User
from app.schemas.cart import (
    AddCartItemRequest,
    CartItemRead,
    CartResponse,
    UpdateCartItemRequest,
)
from app.schemas.catalog import RestaurantRead
from app.security.dependencies import get_current_user
from app.services.cart import (
    CartDishUnavailableError,
    CartItemNotFoundError,
    CartOwnerNotFoundError,
    CartQuantityLimitError,
    CartRestaurantMismatchError,
    CartRestaurantUnavailableError,
    CartServiceError,
    add_dish_to_cart,
    get_user_cart,
    remove_cart_item,
    update_cart_item_quantity,
)

router = APIRouter(prefix="/api/cart", tags=["cart"])
_Response = TypeVar("_Response")


def _cart_response(cart: Cart | None) -> CartResponse:
    if cart is None:
        return CartResponse(
            cart_id=None,
            restaurant=None,
            items=[],
            subtotal=Decimal("0.00"),
            item_count=0,
        )

    if cart.restaurant_id is not None and cart.restaurant is None:
        raise RuntimeError("Cart restaurant could not be loaded.")

    items: list[CartItemRead] = []
    for item in sorted(cart.items, key=lambda row: (row.dish.name, row.dish_id)):
        if item.dish is None:
            raise RuntimeError("Cart dish could not be loaded.")
        line_total = item.dish.price * item.quantity
        items.append(
            CartItemRead(
                item_id=item.id,
                dish_id=item.dish_id,
                dish_name=item.dish.name,
                quantity=item.quantity,
                unit_price=item.dish.price,
                line_total=line_total,
            )
        )

    return CartResponse(
        cart_id=cart.id,
        restaurant=(
            RestaurantRead.model_validate(cart.restaurant)
            if cart.restaurant is not None
            else None
        ),
        items=items,
        subtotal=sum(
            (item.line_total for item in items),
            start=Decimal("0.00"),
        ),
        item_count=sum(item.quantity for item in items),
    )


def _cart_http_error(error: CartServiceError) -> HTTPException:
    if isinstance(error, (CartItemNotFoundError, CartOwnerNotFoundError)):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Cart item not found.",
        )
    if isinstance(error, CartQuantityLimitError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        )
    if isinstance(
        error,
        (
            CartDishUnavailableError,
            CartRestaurantMismatchError,
            CartRestaurantUnavailableError,
        ),
    ):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        )
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="Cart operation could not be completed.",
    )


def _mutate_cart(
    db: Session,
    operation: Callable[[], _Response],
) -> _Response:
    try:
        response = operation()
        db.commit()
        return response
    except CartServiceError as error:
        db.rollback()
        raise _cart_http_error(error) from error
    except Exception:
        db.rollback()
        raise


@router.get("", response_model=CartResponse)
def read_my_cart(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> CartResponse:
    return _cart_response(get_user_cart(db, user_id=current_user.id))


@router.post(
    "/items",
    response_model=CartResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_my_cart_item(
    request: AddCartItemRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> CartResponse:
    def operation() -> CartResponse:
        add_dish_to_cart(
            db,
            user_id=current_user.id,
            dish_id=request.dish_id,
            quantity=request.quantity,
        )
        return _cart_response(get_user_cart(db, user_id=current_user.id))

    return _mutate_cart(db, operation)


@router.patch("/items/{item_id}", response_model=CartResponse)
def update_my_cart_item(
    item_id: UUID,
    request: UpdateCartItemRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> CartResponse:
    def operation() -> CartResponse:
        update_cart_item_quantity(
            db,
            user_id=current_user.id,
            item_id=item_id,
            quantity=request.quantity,
        )
        return _cart_response(get_user_cart(db, user_id=current_user.id))

    return _mutate_cart(db, operation)


@router.delete("/items/{item_id}", response_model=CartResponse)
def delete_my_cart_item(
    item_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> CartResponse:
    def operation() -> CartResponse:
        remove_cart_item(db, user_id=current_user.id, item_id=item_id)
        return _cart_response(get_user_cart(db, user_id=current_user.id))

    return _mutate_cart(db, operation)
