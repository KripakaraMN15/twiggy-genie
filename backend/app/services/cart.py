from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.models import Cart, CartItem, Dish, Restaurant, User
from app.schemas.cart import CartItemRead, CartResponse
from app.schemas.catalog import RestaurantRead

MAX_CART_ITEM_QUANTITY = 99


class CartServiceError(ValueError):
    pass


class CartOwnerNotFoundError(CartServiceError):
    pass


class CartDishUnavailableError(CartServiceError):
    pass


class CartRestaurantUnavailableError(CartServiceError):
    pass


class CartRestaurantMismatchError(CartServiceError):
    pass


class CartItemNotFoundError(CartServiceError):
    pass


class CartQuantityLimitError(CartServiceError):
    pass


def _validate_quantity(quantity: int) -> None:
    if (
        type(quantity) is not int
        or quantity < 1
        or quantity > MAX_CART_ITEM_QUANTITY
    ):
        raise CartQuantityLimitError(
            f"quantity must be between 1 and {MAX_CART_ITEM_QUANTITY}."
        )


def _require_available_restaurant(
    session: Session,
    restaurant_id: str,
) -> Restaurant:
    restaurant = session.scalar(
        select(Restaurant)
        .where(Restaurant.id == restaurant_id)
        .with_for_update()
    )
    if restaurant is None or not restaurant.is_active or not restaurant.is_open:
        raise CartRestaurantUnavailableError(
            "Restaurant is inactive or closed."
        )
    return restaurant


def get_user_cart(session: Session, *, user_id: UUID) -> Cart | None:
    return session.scalar(
        select(Cart)
        .where(Cart.user_id == user_id)
        .options(
            joinedload(Cart.restaurant),
            selectinload(Cart.items).selectinload(CartItem.dish),
        )
    )


def serialize_cart(cart: Cart | None) -> CartResponse:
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


def add_dish_to_cart(
    session: Session,
    *,
    user_id: UUID,
    dish_id: str,
    quantity: int = 1,
) -> Cart:
    """Add a dish within the caller-owned transaction."""
    _validate_quantity(quantity)

    owner_id = session.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if owner_id is None:
        raise CartOwnerNotFoundError("Cart owner does not exist.")

    cart = session.scalar(
        select(Cart).where(Cart.user_id == user_id).with_for_update()
    )
    if cart is None:
        cart = Cart(id=uuid4(), user_id=user_id)
        session.add(cart)
        session.flush()

    dish = session.scalar(
        select(Dish).where(Dish.id == dish_id).with_for_update()
    )
    if dish is None or not dish.is_available:
        raise CartDishUnavailableError("Dish is unavailable.")
    _require_available_restaurant(session, dish.restaurant_id)

    item_count = session.scalar(
        select(func.count())
        .select_from(CartItem)
        .where(CartItem.cart_id == cart.id)
    )
    if item_count and cart.restaurant_id is None:
        raise CartServiceError(
            "Cart contains items but has no assigned restaurant."
        )
    if item_count and cart.restaurant_id != dish.restaurant_id:
        raise CartRestaurantMismatchError(
            "A cart cannot contain dishes from multiple restaurants."
        )

    item = session.scalar(
        select(CartItem)
        .where(CartItem.cart_id == cart.id, CartItem.dish_id == dish.id)
        .with_for_update()
    )
    if item is None:
        session.add(
            CartItem(
                id=uuid4(),
                cart_id=cart.id,
                dish_id=dish.id,
                restaurant_id=dish.restaurant_id,
                quantity=quantity,
            )
        )
    else:
        if item.quantity + quantity > MAX_CART_ITEM_QUANTITY:
            raise CartQuantityLimitError(
                f"A cart item cannot exceed {MAX_CART_ITEM_QUANTITY}."
            )
        item.quantity += quantity
    cart.restaurant_id = dish.restaurant_id
    cart.revision += 1
    session.flush()
    return cart


def update_cart_item_quantity(
    session: Session,
    *,
    user_id: UUID,
    item_id: UUID,
    quantity: int,
) -> Cart:
    """Set an owned cart item quantity within the caller-owned transaction."""
    _validate_quantity(quantity)

    owner_id = session.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if owner_id is None:
        raise CartOwnerNotFoundError("Cart owner does not exist.")

    cart = session.scalar(
        select(Cart).where(Cart.user_id == user_id).with_for_update()
    )
    if cart is None:
        raise CartItemNotFoundError("Cart item does not exist.")

    item = session.scalar(
        select(CartItem)
        .where(CartItem.id == item_id, CartItem.cart_id == cart.id)
        .with_for_update()
    )
    if item is None:
        raise CartItemNotFoundError("Cart item does not exist.")

    dish = session.scalar(
        select(Dish)
        .where(
            Dish.id == item.dish_id,
            Dish.restaurant_id == item.restaurant_id,
        )
        .with_for_update()
    )
    if dish is None or not dish.is_available:
        raise CartDishUnavailableError("Dish is unavailable.")
    if cart.restaurant_id != dish.restaurant_id:
        raise CartRestaurantMismatchError(
            "A cart cannot contain dishes from multiple restaurants."
        )
    _require_available_restaurant(session, dish.restaurant_id)

    item.quantity = quantity
    cart.revision += 1
    session.flush()
    return cart


def remove_cart_item(
    session: Session,
    *,
    user_id: UUID,
    item_id: UUID,
) -> Cart:
    """Remove a cart item within the caller-owned transaction."""
    owner_id = session.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if owner_id is None:
        raise CartOwnerNotFoundError("Cart owner does not exist.")

    cart = session.scalar(
        select(Cart).where(Cart.user_id == user_id).with_for_update()
    )
    if cart is None:
        raise CartItemNotFoundError("Cart item does not exist.")

    item = session.scalar(
        select(CartItem)
        .where(CartItem.id == item_id, CartItem.cart_id == cart.id)
        .with_for_update()
    )
    if item is None:
        raise CartItemNotFoundError("Cart item does not exist.")

    session.delete(item)
    cart.revision += 1
    session.flush()
    remaining_items = session.scalar(
        select(func.count())
        .select_from(CartItem)
        .where(CartItem.cart_id == cart.id)
    )
    if not remaining_items:
        cart.restaurant_id = None
    session.flush()
    return cart
