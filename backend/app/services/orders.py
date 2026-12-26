import hashlib
import json
import math
import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import (
    Address,
    Cart,
    CartItem,
    Dish,
    Order,
    OrderConfirmation,
    OrderItem,
    OrderStatus,
    Restaurant,
    User,
    UserProfile,
)
from app.models.common import utc_now
from app.services.guardrails import (
    GuardrailViolation,
    assert_dish_orderable,
    load_user_profile,
    normalize_allergen,
    requires_high_value_confirmation,
)
from app.services.order_approvals import (
    consume as consume_order_approval,
    find_approved_for_quote,
    invalidate_for_confirmation_token_hash,
)

ORDER_PREVIEW_TTL = timedelta(minutes=5)
DEFAULT_DELIVERY_AVERAGE_SPEED_KMPH = Decimal("25")
EARTH_RADIUS_KM = 6371.0088


class OrderServiceError(ValueError):
    pass


class OrderOwnerNotFoundError(OrderServiceError):
    pass


class OrderAddressNotFoundError(OrderServiceError):
    pass


class InvalidDeliveryAddressError(OrderServiceError):
    pass


class EmptyCartError(OrderServiceError):
    pass


class MixedRestaurantCartError(OrderServiceError):
    pass


class OrderRestaurantUnavailableError(OrderServiceError):
    pass


class OrderDishUnavailableError(OrderServiceError):
    pass


class MissingDeliveryCoordinatesError(OrderServiceError):
    pass


class InvalidOrderConfirmationError(OrderServiceError):
    pass


class StaleOrderPreviewError(OrderServiceError):
    pass


class OrderGuardrailPolicyError(OrderServiceError):
    """A cart dish violates the user's dietary/allergen profile, or the profile is missing."""

    def __init__(self, message: str, *, code: str = "guardrail_violation") -> None:
        super().__init__(message)
        self.code = code


class HighValueConfirmationRequiredError(OrderServiceError):
    """A high-value order cannot be placed without explicit user confirmation."""

    code = "high_value_confirmation_required"


def _assert_dish_orderable(dish: Dish, profile: UserProfile | None) -> None:
    """Fail closed when the dish violates the user's dietary or allergen profile."""
    try:
        assert_dish_orderable(dish, profile)
    except GuardrailViolation as error:
        raise OrderGuardrailPolicyError(str(error), code=error.code) from error


class OrderNotFoundError(OrderServiceError):
    pass


class InvalidOrderTransitionError(OrderServiceError):
    pass


@dataclass(frozen=True)
class EtaBreakdown:
    preparation_minutes: int
    travel_minutes: int
    total_minutes: int


@dataclass(frozen=True)
class QuotedLine:
    cart_item: CartItem
    dish: Dish
    quantity: int
    unit_price: Decimal

    @property
    def line_total(self) -> Decimal:
        return self.unit_price * self.quantity


@dataclass(frozen=True)
class OrderQuote:
    cart: Cart
    cart_items: tuple[CartItem, ...]
    restaurant: Restaurant
    address: Address
    lines: tuple[QuotedLine, ...]
    subtotal: Decimal
    eta: EtaBreakdown
    fingerprint: str


@dataclass(frozen=True)
class OrderPreview:
    confirmation_token: str
    expires_at: datetime
    quote: OrderQuote
    notes: str | None


def _delivery_speed_kmph() -> float:
    configured_speed = os.getenv("DELIVERY_AVERAGE_SPEED_KMPH")
    if configured_speed is None:
        speed = DEFAULT_DELIVERY_AVERAGE_SPEED_KMPH
    else:
        try:
            speed = Decimal(configured_speed)
        except InvalidOperation:
            raise RuntimeError(
                "DELIVERY_AVERAGE_SPEED_KMPH must be a positive finite number."
            ) from None
    if not speed.is_finite() or speed <= 0:
        raise RuntimeError(
            "DELIVERY_AVERAGE_SPEED_KMPH must be a positive finite number."
        )
    return float(speed)


def _haversine_distance_km(
    latitude_a: Decimal,
    longitude_a: Decimal,
    latitude_b: Decimal,
    longitude_b: Decimal,
) -> float:
    lat_a = math.radians(float(latitude_a))
    lon_a = math.radians(float(longitude_a))
    lat_b = math.radians(float(latitude_b))
    lon_b = math.radians(float(longitude_b))
    delta_latitude = lat_b - lat_a
    delta_longitude = lon_b - lon_a
    haversine = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(lat_a)
        * math.cos(lat_b)
        * math.sin(delta_longitude / 2) ** 2
    )
    central_angle = 2 * math.asin(math.sqrt(min(1.0, max(0.0, haversine))))
    return EARTH_RADIUS_KM * central_angle


def _estimate_eta(
    restaurant: Restaurant,
    address: Address,
    lines: tuple[QuotedLine, ...],
) -> EtaBreakdown:
    if address.latitude is None or address.longitude is None:
        raise MissingDeliveryCoordinatesError(
            "Delivery address and restaurant coordinates are required for an ETA."
        )
    preparation_minutes = max(line.dish.prep_minutes for line in lines)
    distance_km = _haversine_distance_km(
        restaurant.lat,
        restaurant.lng,
        address.latitude,
        address.longitude,
    )
    travel_minutes = math.ceil(distance_km / _delivery_speed_kmph() * 60)
    return EtaBreakdown(
        preparation_minutes=preparation_minutes,
        travel_minutes=travel_minutes,
        total_minutes=preparation_minutes + travel_minutes,
    )


def _lock_user(session: Session, user_id: UUID) -> None:
    found_user_id = session.scalar(
        select(User.id).where(User.id == user_id).with_for_update()
    )
    if found_user_id is None:
        raise OrderOwnerNotFoundError("Order owner does not exist.")


def _delivery_address_payload(address: Address) -> dict[str, str | None]:
    return {
        "address_id": str(address.id),
        "recipient_name": address.recipient_name,
        "phone": address.phone,
        "address_line_1": address.address_line_1,
        "address_line_2": address.address_line_2,
        "city": address.city,
        "state": address.state,
        "postal_code": address.postal_code,
        "country": address.country,
        "delivery_instructions": address.delivery_instructions,
        "latitude": None if address.latitude is None else format(address.latitude, "f"),
        "longitude": None
        if address.longitude is None
        else format(address.longitude, "f"),
    }


def _fingerprint(
    *,
    cart: Cart,
    restaurant: Restaurant,
    address: Address,
    lines: tuple[QuotedLine, ...],
    notes: str | None,
    eta: EtaBreakdown,
    profile: UserProfile | None = None,
) -> str:
    # The user's safety-relevant profile state is part of what the preview
    # confirmed, so changing the diet type or declared allergens invalidates
    # previously issued confirmations.
    profile_diet_type = None
    profile_allergens: list[str] | None = None
    if profile is not None:
        diet_type = profile.diet_type
        profile_diet_type = getattr(diet_type, "value", diet_type)
        profile_allergens = sorted(
            {normalize_allergen(value) for value in (profile.allergens or [])}
        )
    contents = {
        "cart_id": str(cart.id),
        "cart_revision": cart.revision,
        "restaurant_id": restaurant.id,
        "restaurant_latitude": format(restaurant.lat, "f"),
        "restaurant_longitude": format(restaurant.lng, "f"),
        "address": _delivery_address_payload(address),
        "notes": notes,
        "profile_safety": {
            "diet_type": profile_diet_type,
            "allergens": profile_allergens,
        },
        "eta": {
            "preparation_minutes": eta.preparation_minutes,
            "travel_minutes": eta.travel_minutes,
            "total_minutes": eta.total_minutes,
        },
        "items": [
            {
                "cart_item_id": str(line.cart_item.id),
                "dish_id": line.dish.id,
                "dish_name": line.dish.name,
                "quantity": line.quantity,
                "unit_price": format(line.unit_price, "f"),
                "prep_minutes": line.dish.prep_minutes,
            }
            for line in lines
        ],
    }
    encoded = json.dumps(contents, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_quote(
    session: Session,
    *,
    user_id: UUID,
    address_id: UUID,
    notes: str | None,
    lock_user: bool = True,
) -> OrderQuote:
    if lock_user:
        _lock_user(session, user_id)

    address = session.scalar(
        select(Address)
        .where(Address.id == address_id, Address.user_id == user_id)
        .with_for_update()
    )
    if address is None:
        raise OrderAddressNotFoundError("Delivery address not found.")

    cart = session.scalar(
        select(Cart).where(Cart.user_id == user_id).with_for_update()
    )
    if cart is None:
        raise EmptyCartError("Cart is empty.")

    cart_items = tuple(
        session.scalars(
            select(CartItem)
            .where(CartItem.cart_id == cart.id)
            .order_by(CartItem.dish_id.asc())
            .with_for_update()
        ).all()
    )
    if not cart_items:
        raise EmptyCartError("Cart is empty.")
    if cart.restaurant_id is None or any(
        item.restaurant_id != cart.restaurant_id for item in cart_items
    ):
        raise MixedRestaurantCartError(
            "Cart items do not belong to one assigned restaurant."
        )

    if address.latitude is None or address.longitude is None:
        raise MissingDeliveryCoordinatesError(
            "Delivery address coordinates are required for an ETA."
        )

    dishes = session.scalars(
        select(Dish)
        .where(Dish.id.in_([item.dish_id for item in cart_items]))
        .order_by(Dish.id.asc())
        .with_for_update()
    ).all()
    dishes_by_id = {dish.id: dish for dish in dishes}
    if len(dishes_by_id) != len(cart_items):
        raise OrderDishUnavailableError("A cart dish no longer exists.")

    profile = load_user_profile(session, user_id)
    lines: list[QuotedLine] = []
    for item in cart_items:
        dish = dishes_by_id[item.dish_id]
        if (
            not dish.is_available
            or dish.restaurant_id != cart.restaurant_id
            or item.restaurant_id != dish.restaurant_id
        ):
            raise OrderDishUnavailableError(
                "A cart dish is unavailable or no longer belongs to its restaurant."
            )
        _assert_dish_orderable(dish, profile)
        lines.append(
            QuotedLine(
                cart_item=item,
                dish=dish,
                quantity=item.quantity,
                unit_price=dish.price,
            )
        )

    restaurant = session.scalar(
        select(Restaurant)
        .where(Restaurant.id == cart.restaurant_id)
        .with_for_update()
    )
    if restaurant is None or not restaurant.is_active or not restaurant.is_open:
        raise OrderRestaurantUnavailableError(
            "Restaurant is inactive or closed."
        )

    delivery_fields = (
        (address.recipient_name, 200),
        (address.phone, 32),
        (address.address_line_1, 255),
        (address.address_line_2, 255),
        (address.city, 100),
        (address.state, 100),
        (address.postal_code, 20),
        (address.country, 100),
        (address.delivery_instructions, 1000),
    )
    if any(value is not None and len(value) > limit for value, limit in delivery_fields):
        raise InvalidDeliveryAddressError(
            "Delivery address fields exceed the order snapshot limits."
        )

    immutable_lines = tuple(lines)
    eta = _estimate_eta(restaurant, address, immutable_lines)
    subtotal = sum(
        (line.line_total for line in immutable_lines),
        start=Decimal("0.00"),
    )
    return OrderQuote(
        cart=cart,
        cart_items=cart_items,
        restaurant=restaurant,
        address=address,
        lines=immutable_lines,
        subtotal=subtotal,
        eta=eta,
        fingerprint=_fingerprint(
            cart=cart,
            restaurant=restaurant,
            address=address,
            lines=immutable_lines,
            notes=notes,
            eta=eta,
            profile=profile,
        ),
    )


def create_order_preview(
    session: Session,
    *,
    user_id: UUID,
    address_id: UUID,
    notes: str | None = None,
) -> OrderPreview:
    quote = _load_quote(
        session,
        user_id=user_id,
        address_id=address_id,
        notes=notes,
    )
    now = utc_now()
    token = secrets.token_urlsafe(32)
    confirmation = OrderConfirmation(
        id=uuid4(),
        cart_id=quote.cart.id,
        cart_revision=quote.cart.revision,
        address_id=quote.address.id,
        preview_fingerprint=quote.fingerprint,
        user_id=user_id,
        token_hash=hashlib.sha256(token.encode("utf-8")).hexdigest(),
        expires_at=now + ORDER_PREVIEW_TTL,
    )
    session.add(confirmation)
    session.flush()
    return OrderPreview(
        confirmation_token=token,
        expires_at=confirmation.expires_at,
        quote=quote,
        notes=notes,
    )


def _invalidate_stale_preview(
    session: Session,
    confirmation: OrderConfirmation,
    *,
    now: datetime,
    reason: str,
) -> None:
    confirmation.used_at = now
    # Stale previews can no longer authorize their high-value approvals either.
    invalidate_for_confirmation_token_hash(
        session,
        user_id=confirmation.user_id,
        confirmation_token_hash=confirmation.token_hash,
        now=now,
    )
    session.flush()
    raise StaleOrderPreviewError(reason)


def place_order(
    session: Session,
    *,
    user_id: UUID,
    address_id: UUID,
    confirmation_token: str,
    notes: str | None = None,
) -> Order:
    _lock_user(session, user_id)
    now = utc_now()
    token_hash = hashlib.sha256(confirmation_token.encode("utf-8")).hexdigest()
    confirmation = session.scalar(
        select(OrderConfirmation)
        .where(
            OrderConfirmation.user_id == user_id,
            OrderConfirmation.token_hash == token_hash,
        )
        .with_for_update()
    )
    if (
        confirmation is None
        or confirmation.used_at is not None
        or confirmation.order_id is not None
        or confirmation.expires_at <= now
    ):
        raise InvalidOrderConfirmationError(
            "Order confirmation is invalid, expired, or already used."
        )

    if confirmation.address_id != address_id:
        requested_address_id = session.scalar(
            select(Address.id).where(
                Address.id == address_id,
                Address.user_id == user_id,
            )
        )
        if requested_address_id is None:
            raise OrderAddressNotFoundError("Delivery address not found.")
        _invalidate_stale_preview(
            session,
            confirmation,
            now=now,
            reason="Order preview is stale; create a new preview.",
        )

    try:
        quote = _load_quote(
            session,
            user_id=user_id,
            address_id=address_id,
            notes=notes,
            lock_user=False,
        )
    except (
        EmptyCartError,
        MixedRestaurantCartError,
        OrderRestaurantUnavailableError,
        OrderDishUnavailableError,
        OrderGuardrailPolicyError,
        MissingDeliveryCoordinatesError,
        OrderAddressNotFoundError,
        InvalidDeliveryAddressError,
    ) as error:
        _invalidate_stale_preview(
            session,
            confirmation,
            now=now,
            reason=f"Order preview is stale: {error}",
        )

    if (
        quote.cart.id != confirmation.cart_id
        or quote.cart.revision != confirmation.cart_revision
        or confirmation.preview_fingerprint is None
        or quote.fingerprint != confirmation.preview_fingerprint
    ):
        _invalidate_stale_preview(
            session,
            confirmation,
            now=now,
            reason="Order preview is stale; create a new preview.",
        )

    approval = None
    if requires_high_value_confirmation(quote.subtotal):
        approval = find_approved_for_quote(
            session,
            user_id=user_id,
            confirmation_token_hash=token_hash,
            quote=quote,
            now=now,
        )
        if approval is None:
            raise HighValueConfirmationRequiredError(
                "This order total requires explicit confirmation in the app "
                "before it can be placed."
            )

    order = Order(
        id=uuid4(),
        user_id=user_id,
        restaurant_id=quote.restaurant.id,
        address_id=quote.address.id,
        status=OrderStatus.PLACED,
        total_amount=quote.subtotal,
        notes=notes,
        eta_minutes=quote.eta.total_minutes,
        restaurant_name=quote.restaurant.name,
        restaurant_description=quote.restaurant.description,
        restaurant_cuisine=quote.restaurant.cuisine,
        restaurant_address=quote.restaurant.address,
        restaurant_city=quote.restaurant.city,
        restaurant_latitude=quote.restaurant.lat,
        restaurant_longitude=quote.restaurant.lng,
        restaurant_rating=quote.restaurant.rating,
        restaurant_open_hours=quote.restaurant.open_hours,
        restaurant_is_open=quote.restaurant.is_open,
        restaurant_price_band=quote.restaurant.price_band,
        delivery_recipient_name=quote.address.recipient_name,
        delivery_phone=quote.address.phone,
        delivery_address_line_1=quote.address.address_line_1,
        delivery_address_line_2=quote.address.address_line_2,
        delivery_city=quote.address.city,
        delivery_state=quote.address.state,
        delivery_postal_code=quote.address.postal_code,
        delivery_country=quote.address.country,
        delivery_instructions=quote.address.delivery_instructions,
        delivery_latitude=quote.address.latitude,
        delivery_longitude=quote.address.longitude,
    )
    session.add(order)
    session.flush()

    session.add_all(
        [
            OrderItem(
                id=uuid4(),
                order_id=order.id,
                dish_id=line.dish.id,
                dish_name=line.dish.name,
                quantity=line.quantity,
                unit_price=line.unit_price,
            )
            for line in quote.lines
        ]
    )
    session.flush()

    confirmation.order_id = order.id
    confirmation.used_at = now
    if approval is not None:
        # High-value approval consumption is atomic with placement and with
        # consumption of the underlying M3 confirmation token.
        consume_order_approval(session, approval=approval, now=now)
    for cart_item in quote.cart_items:
        session.delete(cart_item)
    session.flush()
    quote.cart.restaurant_id = None
    quote.cart.revision += 1
    session.flush()
    return order


_NEXT_STATUS = {
    OrderStatus.PLACED: (OrderStatus.ACCEPTED, "accepted_at"),
    OrderStatus.ACCEPTED: (OrderStatus.PREPARING, "preparing_at"),
    OrderStatus.PREPARING: (OrderStatus.OUT_FOR_DELIVERY, "out_for_delivery_at"),
    OrderStatus.OUT_FOR_DELIVERY: (OrderStatus.DELIVERED, "delivered_at"),
}


def advance_order_status(
    session: Session,
    *,
    order_id: UUID,
    next_status: OrderStatus,
) -> Order:
    order = session.scalar(
        select(Order).where(Order.id == order_id).with_for_update()
    )
    if order is None:
        raise OrderNotFoundError("Order not found.")

    transition = _NEXT_STATUS.get(order.status)
    if transition is None or transition[0] != next_status:
        raise InvalidOrderTransitionError(
            f"Cannot transition order from {order.status.value} to {next_status.value}."
        )

    order.status = next_status
    setattr(order, transition[1], utc_now())
    session.flush()
    return order


def cancel_order(
    session: Session,
    *,
    user_id: UUID,
    order_id: UUID,
) -> Order:
    _lock_user(session, user_id)
    order = session.scalar(
        select(Order)
        .where(Order.id == order_id, Order.user_id == user_id)
        .with_for_update()
    )
    if order is None:
        raise OrderNotFoundError("Order not found.")
    if order.status is not OrderStatus.PLACED:
        raise InvalidOrderTransitionError(
            "Orders can only be cancelled before restaurant acceptance."
        )

    order.status = OrderStatus.CANCELLED
    order.cancelled_at = utc_now()
    session.flush()
    return order
