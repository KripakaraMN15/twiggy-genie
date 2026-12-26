from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from threading import Barrier, Lock
from uuid import UUID, uuid4

import pytest
from jose import jwt
from sqlalchemy import delete, event, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

pytestmark = pytest.mark.integration

_PASSWORD = "integration-test-password"
_ADDRESS = {
    "recipient_name": "Twiggy Test",
    "phone": "+14155550123",
    "address_line_1": "1 Integration Street",
    "city": "Bengaluru",
    "state": "Karnataka",
    "postal_code": "560001",
}


def _signup(client, *, phone=None):
    email = f"m1+{uuid4().hex}@example.com"
    payload = {
        "email": email,
        "password": _PASSWORD,
        "first_name": "Test",
        "last_name": "Account",
        "diet_type": "veg",
        "dietary_preferences": ["low-spice"],
        "allergens": ["dairy"],
    }
    if phone is not None:
        payload["phone"] = phone

    response = client.post("/api/auth/signup", json=payload)
    assert response.status_code == 201
    return email, payload, response


def _login(client, email):
    response = client.post(
        "/api/auth/login",
        json={"email": email, "password": _PASSWORD},
    )
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['token']}"}


def _create_catalog(session, *, restaurant_ids, dish_ids_by_restaurant):
    from app.models import Dish, Restaurant

    for restaurant_id in restaurant_ids:
        session.add(
            Restaurant(
                id=restaurant_id,
                name=f"Test Restaurant {restaurant_id}",
                city="Bengaluru",
                cuisine="Test",
                description="Integration test restaurant",
                lat=Decimal("12.900000"),
                lng=Decimal("77.600000"),
                rating=Decimal("4.00"),
                open_hours="10:00-22:00",
                is_open=True,
                price_band=2,
            )
        )
    for restaurant_id, dish_ids in dish_ids_by_restaurant.items():
        for dish_id in dish_ids:
            session.add(
                Dish(
                    id=dish_id,
                    restaurant_id=restaurant_id,
                    name=f"Test Dish {dish_id}",
                    price=Decimal("100.00"),
                    veg_type="veg",
                    jain_friendly=True,
                    spice_level=1,
                    # Explicit allergen metadata: these tests sign up a profile
                    # that declares dairy, and M5.2 treats empty allergen
                    # metadata as unverifiable rather than allergen-free.
                    allergens=["gluten"],
                    prep_minutes=10,
                    rating=Decimal("4.00"),
                    is_vegetarian=True,
                    is_available=True,
                )
            )


def _delete_test_catalog(database, *, restaurant_ids, dish_ids, user_id=None):
    from app.models import Cart, CartItem, Dish, Restaurant

    with database.session_factory.begin() as session:
        if user_id is not None:
            session.execute(
                delete(CartItem).where(CartItem.dish_id.in_(dish_ids))
            )
            session.execute(
                update(Cart)
                .where(Cart.user_id == user_id)
                .values(restaurant_id=None)
            )
        session.execute(delete(Dish).where(Dish.id.in_(dish_ids)))
        session.execute(delete(Restaurant).where(Restaurant.id.in_(restaurant_ids)))


def test_signup_login_and_me_persist_safe_user_and_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email, payload, signup = _signup(client)
    body = signup.json()
    assert body["email"] == email
    assert body["profile"]["first_name"] == "Test"
    assert body["profile"]["dietary_preferences"] == ["low-spice"]
    assert "password" not in body
    assert "password_hash" not in body

    headers = _login(client, email.upper())
    claims = jwt.get_unverified_claims(
        headers["Authorization"].removeprefix("Bearer ")
    )
    me = client.get("/api/auth/me", headers=headers)

    assert me.status_code == 200
    assert me.json()["id"] == claims["sub"]
    assert me.json()["email"] == email
    assert "password_hash" not in me.json()
    with database.session_factory() as session:
        user = session.get(User, UUID(claims["sub"]))
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == UUID(claims["sub"]))
        )
    assert user is not None
    assert user.email == payload["email"]
    assert user.password_hash.startswith("$argon2")
    assert profile is not None
    assert profile.budget is None


def test_signup_rejects_duplicate_normalized_email_and_phone(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, payload, _ = _signup(client, phone="+1 (415) 555-0100")

    duplicate_email = {**payload, "email": email.upper()}
    duplicate_phone = {
        **payload,
        "email": f"m1+{uuid4().hex}@example.com",
        "phone": "+14155550100",
    }

    assert client.post("/api/auth/signup", json=duplicate_email).status_code == 409
    assert client.post("/api/auth/signup", json=duplicate_phone).status_code == 409


def test_address_coordinate_validation_and_paired_nulls(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Address

    client, _ = evaluator_integration_client
    email, _, signup = _signup(client)
    headers = _login(client, email)

    valid = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "latitude": 12.971599, "longitude": 77.594566},
    )
    missing_longitude = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "latitude": 12.971599},
    )
    out_of_range = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "latitude": 91, "longitude": 77},
    )

    assert valid.status_code == 201
    assert Decimal(valid.json()["latitude"]) == Decimal("12.971599")
    assert Decimal(valid.json()["longitude"]) == Decimal("77.594566")
    assert missing_longitude.status_code == 422
    assert out_of_range.status_code == 422

    address_id = valid.json()["id"]
    cleared = client.patch(
        f"/api/users/me/addresses/{address_id}",
        headers=headers,
        json={"latitude": None, "longitude": None},
    )
    assert cleared.status_code == 200
    assert cleared.json()["latitude"] is None
    assert cleared.json()["longitude"] is None

    with postgres_test_database.session_factory() as session:
        session.add(
            Address(
                id=uuid4(),
                user_id=UUID(signup.json()["id"]),
                recipient_name="Invalid Coordinate Pair",
                phone=_ADDRESS["phone"],
                address_line_1=_ADDRESS["address_line_1"],
                city=_ADDRESS["city"],
                state=_ADDRESS["state"],
                postal_code=_ADDRESS["postal_code"],
                country="India",
                latitude=Decimal("12.000000"),
                longitude=None,
                is_default=False,
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_concurrent_signup_for_same_email_creates_only_one_account(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email = f"m1+{uuid4().hex}@example.com"
    payload = {
        "email": email,
        "password": _PASSWORD,
        "first_name": "Race",
        "diet_type": "veg",
    }
    barrier = Barrier(2)
    check_lock = Lock()
    checks_seen = 0

    def synchronize_duplicate_checks(
        connection,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):
        nonlocal checks_seen
        normalized_statement = statement.upper()
        if not normalized_statement.lstrip().startswith("SELECT"):
            return
        if "FROM USERS" not in normalized_statement:
            return
        with check_lock:
            checks_seen += 1
            should_wait = checks_seen <= 2
        if should_wait:
            barrier.wait(timeout=10)

    event.listen(database.engine, "before_cursor_execute", synchronize_duplicate_checks)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            responses = list(
                executor.map(
                    lambda _: client.post("/api/auth/signup", json=payload),
                    range(2),
                )
            )
    finally:
        event.remove(database.engine, "before_cursor_execute", synchronize_duplicate_checks)

    assert checks_seen == 2
    assert sorted(response.status_code for response in responses) == [201, 409]
    with database.session_factory() as session:
        user = session.scalar(select(User).where(User.email == email))
        assert user is not None
        assert session.scalar(
            select(func.count()).select_from(UserProfile).where(
                UserProfile.user_id == user.id
            )
        ) == 1


def test_signup_flush_failure_rolls_back_user_and_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email = f"m1+{uuid4().hex}@example.com"
    inserted_user_ids: list[UUID] = []
    failure_injected = False

    def fail_after_signup_flush(session: Session, flush_context: object) -> None:
        nonlocal failure_injected
        if failure_injected:
            return
        users = [entity for entity in session.new if isinstance(entity, User)]
        profiles = [entity for entity in session.new if isinstance(entity, UserProfile)]
        if users and profiles:
            inserted_user_ids.extend(user.id for user in users)
            failure_injected = True
            raise RuntimeError("simulated post-flush signup failure")

    session_class = database.session_factory.class_
    event.listen(session_class, "after_flush", fail_after_signup_flush)
    try:
        response = client.post(
            "/api/auth/signup",
            json={
                "email": email,
                "password": _PASSWORD,
                "first_name": "Rollback",
                "diet_type": "veg",
            },
        )
    finally:
        event.remove(session_class, "after_flush", fail_after_signup_flush)

    assert failure_injected
    assert response.status_code == 500
    assert inserted_user_ids
    with database.session_factory() as session:
        assert session.scalar(
            select(func.count()).select_from(User).where(
                User.id.in_(inserted_user_ids)
            )
        ) == 0
        assert session.scalar(
            select(func.count()).select_from(UserProfile).where(
                UserProfile.user_id.in_(inserted_user_ids)
            )
        ) == 0


def test_profile_get_and_partial_update_only_change_authenticated_profile(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import User, UserProfile

    client, database = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    before = client.get("/api/users/me/profile", headers=headers)
    updated = client.patch(
        "/api/users/me/profile",
        headers=headers,
        json={"city": "Pune", "budget": 725},
    )

    assert before.status_code == 200
    assert updated.status_code == 200
    assert updated.json()["city"] == "Pune"
    assert Decimal(updated.json()["budget"]) == Decimal("725.00")
    assert updated.json()["first_name"] == "Test"
    with database.session_factory() as session:
        user = session.scalar(select(User).where(User.email == email))
        profile = session.scalar(
            select(UserProfile).where(UserProfile.user_id == user.id)
        )
    assert profile.city == "Pune"
    assert profile.budget == Decimal("725.00")


def test_order_eta_lifecycle_and_delivery_snapshot_persist_independently_of_address(
    evaluator_integration_client,
    postgres_test_database,
):
    from datetime import datetime, timezone

    from app.models import Address, Order, OrderItem, OrderStatus, Restaurant

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    headers = _login(client, email)
    address = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={
            **_ADDRESS,
            "recipient_name": "Asha Rao",
            "latitude": 12.971599,
            "longitude": 77.594566,
        },
    )
    assert address.status_code == 201
    user_id = UUID(signup.json()["id"])
    restaurant_id = f"T{uuid4().hex[:3].upper()}"
    dish_id = f"T{uuid4().hex[:4].upper()}"
    order_id = uuid4()
    now = datetime.now(timezone.utc)

    try:
        with database.session_factory.begin() as session:
            _create_catalog(
                session,
                restaurant_ids=[restaurant_id],
                dish_ids_by_restaurant={restaurant_id: [dish_id]},
            )
            session.flush()
            restaurant = session.get(Restaurant, restaurant_id)
            restaurant_snapshot = {
                "restaurant_name": restaurant.name,
                "restaurant_description": restaurant.description,
                "restaurant_cuisine": restaurant.cuisine,
                "restaurant_address": restaurant.address,
                "restaurant_city": restaurant.city,
                "restaurant_latitude": restaurant.lat,
                "restaurant_longitude": restaurant.lng,
                "restaurant_rating": restaurant.rating,
                "restaurant_open_hours": restaurant.open_hours,
                "restaurant_is_open": restaurant.is_open,
                "restaurant_price_band": restaurant.price_band,
            }
            session.add(
                Order(
                    id=order_id,
                    user_id=user_id,
                    restaurant_id=restaurant_id,
                    address_id=UUID(address.json()["id"]),
                    status=OrderStatus.PREPARING,
                    total_amount=Decimal("100.00"),
                    eta_minutes=35,
                    **restaurant_snapshot,
                    accepted_at=now,
                    preparing_at=now,
                    delivery_recipient_name="Asha Rao",
                    delivery_phone=_ADDRESS["phone"],
                    delivery_address_line_1=_ADDRESS["address_line_1"],
                    delivery_city=_ADDRESS["city"],
                    delivery_state=_ADDRESS["state"],
                    delivery_postal_code=_ADDRESS["postal_code"],
                    delivery_country="India",
                    delivery_latitude=Decimal("12.971599"),
                    delivery_longitude=Decimal("77.594566"),
                )
            )
            session.add(
                OrderItem(
                    id=uuid4(),
                    order_id=order_id,
                    dish_id=dish_id,
                    dish_name="Snapshot Dish",
                    quantity=1,
                    unit_price=Decimal("100.00"),
                )
            )

        with database.session_factory.begin() as session:
            legacy_compatible_order = Order(
                id=uuid4(),
                user_id=user_id,
                restaurant_id=restaurant_id,
                address_id=UUID(address.json()["id"]),
                total_amount=Decimal("0.00"),
                **restaurant_snapshot,
            )
            legacy_order_id = legacy_compatible_order.id
            session.add(legacy_compatible_order)

        changed = client.patch(
            f"/api/users/me/addresses/{address.json()['id']}",
            headers=headers,
            json={"city": "Pune"},
        )
        assert changed.status_code == 200

        with database.session_factory() as session:
            order = session.get(Order, order_id)
            legacy_order = session.get(Order, legacy_order_id)
            item = session.scalar(
                select(OrderItem).where(OrderItem.order_id == order_id)
            )
            current_address = session.get(Address, UUID(address.json()["id"]))
            assert current_address.city == "Pune"
            assert order.eta_minutes == 35
            assert order.accepted_at is not None
            assert order.preparing_at is not None
            assert order.delivery_city == "Bengaluru"
            assert order.delivery_address_line_1 == _ADDRESS["address_line_1"]
            assert order.delivery_latitude == Decimal("12.971599")
            assert order.delivery_longitude == Decimal("77.594566")
            assert order.restaurant_name == restaurant_snapshot["restaurant_name"]
            assert item.dish_name == "Snapshot Dish"
            assert item.unit_price == Decimal("100.00")
            assert legacy_order.eta_minutes is None
            assert legacy_order.delivery_city is None
    finally:
        with database.session_factory.begin() as session:
            session.execute(delete(Order).where(Order.user_id == user_id))
        _delete_test_catalog(
            database,
            restaurant_ids=[restaurant_id],
            dish_ids=[dish_id],
            user_id=user_id,
        )


def test_cart_service_rejects_mixed_restaurants_and_resets_empty_cart(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem
    from app.services.cart import (
        CartRestaurantMismatchError,
        add_dish_to_cart,
        remove_cart_item,
    )

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    user_id = UUID(signup.json()["id"])
    restaurant_a = f"T{uuid4().hex[:3].upper()}"
    restaurant_b = f"T{uuid4().hex[:3].upper()}"
    dish_a1 = f"T{uuid4().hex[:4].upper()}"
    dish_a2 = f"T{uuid4().hex[:4].upper()}"
    dish_b = f"T{uuid4().hex[:4].upper()}"
    restaurant_ids = [restaurant_a, restaurant_b]
    dish_ids = [dish_a1, dish_a2, dish_b]

    try:
        with database.session_factory.begin() as session:
            _create_catalog(
                session,
                restaurant_ids=restaurant_ids,
                dish_ids_by_restaurant={
                    restaurant_a: [dish_a1, dish_a2],
                    restaurant_b: [dish_b],
                },
            )

        with database.session_factory.begin() as session:
            cart = add_dish_to_cart(
                session,
                user_id=user_id,
                dish_id=dish_a1,
                quantity=2,
            )
            cart_id = cart.id
            add_dish_to_cart(
                session,
                user_id=user_id,
                dish_id=dish_a2,
                quantity=1,
            )
            with pytest.raises(CartRestaurantMismatchError):
                add_dish_to_cart(
                    session,
                    user_id=user_id,
                    dish_id=dish_b,
                    quantity=1,
                )

        try:
            with database.session_factory() as invalid_session:
                invalid_session.add(
                    CartItem(
                        id=uuid4(),
                        cart_id=cart_id,
                        dish_id=dish_b,
                        restaurant_id=restaurant_b,
                        quantity=1,
                    )
                )
                invalid_session.commit()
        except IntegrityError:
            pass
        else:
            pytest.fail("Database accepted a cart item from a different restaurant.")

        with database.session_factory() as read_session:
            persisted_cart = read_session.get(Cart, cart_id)
            items = read_session.scalars(
                select(CartItem).where(CartItem.cart_id == cart_id)
            ).all()
            assert persisted_cart.restaurant_id == restaurant_a
            assert len(items) == 2
            first_item_id = next(item.id for item in items if item.dish_id == dish_a1)
            second_item_id = next(item.id for item in items if item.dish_id == dish_a2)

        with database.session_factory.begin() as session:
            remove_cart_item(session, user_id=user_id, item_id=first_item_id)
            empty_cart = remove_cart_item(
                session,
                user_id=user_id,
                item_id=second_item_id,
            )
            assert empty_cart.restaurant_id is None
            changed_cart = add_dish_to_cart(
                session,
                user_id=user_id,
                dish_id=dish_b,
            )
            assert changed_cart.restaurant_id == restaurant_b
    finally:
        _delete_test_catalog(
            database,
            restaurant_ids=restaurant_ids,
            dish_ids=dish_ids,
            user_id=user_id,
        )


def test_cart_service_does_not_commit_unrelated_pending_changes(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, UserProfile
    from app.services.cart import add_dish_to_cart

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    user_id = UUID(signup.json()["id"])
    restaurant_id = f"T{uuid4().hex[:3].upper()}"
    dish_id = f"T{uuid4().hex[:4].upper()}"

    try:
        with database.session_factory.begin() as session:
            _create_catalog(
                session,
                restaurant_ids=[restaurant_id],
                dish_ids_by_restaurant={restaurant_id: [dish_id]},
            )

        with database.session_factory() as session:
            profile = session.scalar(
                select(UserProfile).where(UserProfile.user_id == user_id)
            )
            original_city = profile.city
            profile.city = "Uncommitted cart-service test change"
            add_dish_to_cart(session, user_id=user_id, dish_id=dish_id)

        with database.session_factory() as session:
            persisted_profile = session.scalar(
                select(UserProfile).where(UserProfile.user_id == user_id)
            )
            cart = session.scalar(select(Cart).where(Cart.user_id == user_id))
            assert persisted_profile.city == original_city
            assert cart is None
    finally:
        _delete_test_catalog(
            database,
            restaurant_ids=[restaurant_id],
            dish_ids=[dish_id],
            user_id=user_id,
        )


def test_caller_can_roll_back_cart_operation(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart
    from app.services.cart import add_dish_to_cart

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    user_id = UUID(signup.json()["id"])
    restaurant_id = f"T{uuid4().hex[:3].upper()}"
    dish_id = f"T{uuid4().hex[:4].upper()}"

    try:
        with database.session_factory.begin() as session:
            _create_catalog(
                session,
                restaurant_ids=[restaurant_id],
                dish_ids_by_restaurant={restaurant_id: [dish_id]},
            )

        with database.session_factory() as session:
            add_dish_to_cart(session, user_id=user_id, dish_id=dish_id)
            session.rollback()

        with database.session_factory() as session:
            assert session.scalar(select(Cart).where(Cart.user_id == user_id)) is None
    finally:
        _delete_test_catalog(
            database,
            restaurant_ids=[restaurant_id],
            dish_ids=[dish_id],
            user_id=user_id,
        )


def test_caller_rollback_after_cart_service_failure_leaves_no_partial_cart(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart
    from app.services.cart import CartDishUnavailableError, add_dish_to_cart

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    user_id = UUID(signup.json()["id"])

    with database.session_factory() as session:
        with pytest.raises(CartDishUnavailableError):
            with session.begin():
                add_dish_to_cart(
                    session,
                    user_id=user_id,
                    dish_id=f"T{uuid4().hex[:4].upper()}",
                )

    with database.session_factory() as session:
        assert session.scalar(select(Cart).where(Cart.user_id == user_id)) is None


def test_concurrent_cart_adds_cannot_assign_two_restaurants(
    evaluator_integration_client,
    postgres_test_database,
):
    from app.models import Cart, CartItem
    from app.services.cart import CartRestaurantMismatchError, add_dish_to_cart

    client, database = evaluator_integration_client
    email, _, signup = _signup(client)
    user_id = UUID(signup.json()["id"])
    restaurant_ids = [
        f"T{uuid4().hex[:3].upper()}",
        f"T{uuid4().hex[:3].upper()}",
    ]
    dish_ids = [f"T{uuid4().hex[:4].upper()}" for _ in restaurant_ids]

    try:
        with database.session_factory.begin() as session:
            _create_catalog(
                session,
                restaurant_ids=restaurant_ids,
                dish_ids_by_restaurant={
                    restaurant_id: [dish_id]
                    for restaurant_id, dish_id in zip(
                        restaurant_ids,
                        dish_ids,
                        strict=True,
                    )
                },
            )

        def add_one(dish_id):
            with database.session_factory() as session:
                try:
                    with session.begin():
                        cart = add_dish_to_cart(
                            session,
                            user_id=user_id,
                            dish_id=dish_id,
                        )
                    return ("added", cart.restaurant_id)
                except CartRestaurantMismatchError:
                    return ("rejected", None)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(add_one, dish_ids))

        assert sorted(result[0] for result in results) == ["added", "rejected"]
        assigned_restaurants = {result[1] for result in results if result[0] == "added"}
        assert len(assigned_restaurants) == 1
        with database.session_factory() as session:
            cart = session.scalar(select(Cart).where(Cart.user_id == user_id))
            items = session.scalars(
                select(CartItem).where(CartItem.cart_id == cart.id)
            ).all()
        assert cart.restaurant_id in restaurant_ids
        assert len(items) == 1
        assert items[0].restaurant_id == cart.restaurant_id
    finally:
        _delete_test_catalog(
            database,
            restaurant_ids=restaurant_ids,
            dish_ids=dish_ids,
            user_id=user_id,
        )


def test_address_crud_enforces_single_default_transactionally(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    first = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "label": "Home", "is_default": True},
    )
    second = client.post(
        "/api/users/me/addresses",
        headers=headers,
        json={**_ADDRESS, "label": "Office", "is_default": True},
    )

    assert first.status_code == second.status_code == 201
    first_id = first.json()["id"]
    second_id = second.json()["id"]
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert len(addresses) == 2
    assert [address["id"] for address in addresses if address["is_default"]] == [
        second_id
    ]

    updated = client.patch(
        f"/api/users/me/addresses/{first_id}",
        headers=headers,
        json={"is_default": True, "address_line_2": "Unit 4"},
    )
    assert updated.status_code == 200
    assert updated.json()["address_line_2"] == "Unit 4"
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert [address["id"] for address in addresses if address["is_default"]] == [
        first_id
    ]

    deleted = client.delete(
        f"/api/users/me/addresses/{second_id}",
        headers=headers,
    )
    assert deleted.status_code == 204
    assert [
        address["id"]
        for address in client.get("/api/users/me/addresses", headers=headers).json()
    ] == [first_id]


def test_concurrent_default_address_creation_keeps_one_default(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    email, _, _ = _signup(client)
    headers = _login(client, email)

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(
            executor.map(
                lambda label: client.post(
                    "/api/users/me/addresses",
                    headers=headers,
                    json={**_ADDRESS, "label": label, "is_default": True},
                ),
                ("Home", "Office"),
            )
        )

    assert all(response.status_code == 201 for response in responses)
    addresses = client.get("/api/users/me/addresses", headers=headers).json()
    assert len(addresses) == 2
    assert sum(address["is_default"] for address in addresses) == 1


def test_users_cannot_read_or_mutate_another_users_address_or_profile(
    evaluator_integration_client,
):
    client, _ = evaluator_integration_client
    first_email, _, _ = _signup(client)
    second_email, _, _ = _signup(client)
    first_headers = _login(client, first_email)
    second_headers = _login(client, second_email)

    address = client.post(
        "/api/users/me/addresses",
        headers=first_headers,
        json=_ADDRESS,
    )
    address_id = address.json()["id"]

    assert client.get("/api/users/me/addresses", headers=second_headers).json() == []
    assert (
        client.patch(
            f"/api/users/me/addresses/{address_id}",
            headers=second_headers,
            json={"city": "Pune"},
        ).status_code
        == 404
    )
    assert (
        client.delete(
            f"/api/users/me/addresses/{address_id}",
            headers=second_headers,
        ).status_code
        == 404
    )

    assert (
        client.patch(
            "/api/users/me/profile",
            headers=second_headers,
            json={"city": "Chennai"},
        ).status_code
        == 200
    )
    first_profile = client.get("/api/users/me/profile", headers=first_headers)
    second_profile = client.get("/api/users/me/profile", headers=second_headers)
    assert first_profile.json()["city"] is None
    assert second_profile.json()["city"] == "Chennai"
