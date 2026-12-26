from collections.abc import Callable
from typing import Annotated, TypeVar
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import User
from app.schemas.cart import (
    AddCartItemRequest,
    CartResponse,
    UpdateCartItemRequest,
)
from app.security.dependencies import get_current_user
from app.services.cart import (
    CartGuardrailPolicyError,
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
    serialize_cart,
    update_cart_item_quantity,
)

router = APIRouter(prefix="/api/cart", tags=["cart"])
_Response = TypeVar("_Response")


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
    if isinstance(error, CartGuardrailPolicyError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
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
    return serialize_cart(get_user_cart(db, user_id=current_user.id))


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
        return serialize_cart(get_user_cart(db, user_id=current_user.id))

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
        return serialize_cart(get_user_cart(db, user_id=current_user.id))

    return _mutate_cart(db, operation)


@router.delete("/items/{item_id}", response_model=CartResponse)
def delete_my_cart_item(
    item_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> CartResponse:
    def operation() -> CartResponse:
        remove_cart_item(db, user_id=current_user.id, item_id=item_id)
        return serialize_cart(get_user_cart(db, user_id=current_user.id))

    return _mutate_cart(db, operation)
