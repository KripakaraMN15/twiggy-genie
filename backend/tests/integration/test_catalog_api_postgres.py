from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import delete

pytestmark = pytest.mark.integration


def _new_restaurant_id() -> str:
    return f"T{uuid4().hex[:3].upper()}"


def _new_dish_id() -> str:
    return f"T{uuid4().hex[:4].upper()}"


def _restaurant(
    restaurant_id: str,
    *,
    name: str,
    city: str,
    cuisine: str,
    rating: str,
    price_band: int,
    is_open: bool = True,
    is_active: bool = True,
):
    from app.models import Restaurant

    return Restaurant(
        id=restaurant_id,
        name=name,
        description="Catalog test description",
        cuisine=cuisine,
        address="1 Catalog Test Street",
        city=city,
        lat=Decimal("12.900000"),
        lng=Decimal("77.600000"),
        rating=Decimal(rating),
        open_hours="10:00-22:00",
        is_open=is_open,
        price_band=price_band,
        is_active=is_active,
    )


def _dish(
    restaurant_id: str,
    *,
    name: str,
    veg_type: str,
    jain_friendly: bool,
    allergens: list[str],
    price: str,
    rating: str,
    is_available: bool = True,
    category: str = "Main",
):
    from app.models import Dish

    return Dish(
        id=_new_dish_id(),
        restaurant_id=restaurant_id,
        name=name,
        description="Catalog test dish description",
        category=category,
        price=Decimal(price),
        veg_type=veg_type,
        jain_friendly=jain_friendly,
        spice_level=2,
        allergens=allergens,
        prep_minutes=15,
        rating=Decimal(rating),
        is_vegetarian=veg_type == "veg",
        is_available=is_available,
    )


def _delete_catalog(database, restaurant_ids: list[str]) -> None:
    from app.models import Dish, Restaurant

    with database.session_factory.begin() as session:
        session.execute(
            delete(Dish).where(Dish.restaurant_id.in_(restaurant_ids))
        )
        session.execute(
            delete(Restaurant).where(Restaurant.id.in_(restaurant_ids))
        )


def test_restaurant_discovery_filters_pagination_and_visibility(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    restaurant_specs = [
        (_new_restaurant_id(), "Beta", "Bengaluru", "South Indian", "4.60", 2, True, True),
        (_new_restaurant_id(), "Alpha", "Bengaluru", "North Indian", "4.00", 3, False, True),
        (_new_restaurant_id(), "Alpha", "Mysuru", "South Indian", "3.50", 2, True, True),
        (_new_restaurant_id(), "Hidden", "Bengaluru", "South Indian", "4.90", 2, True, False),
    ]
    restaurant_ids = [spec[0] for spec in restaurant_specs]
    try:
        with database.session_factory.begin() as session:
            for (
                restaurant_id,
                name,
                city,
                cuisine,
                rating,
                price_band,
                is_open,
                is_active,
            ) in restaurant_specs:
                session.add(
                    _restaurant(
                        restaurant_id,
                        name=name,
                        city=city,
                        cuisine=cuisine,
                        rating=rating,
                        price_band=price_band,
                        is_open=is_open,
                        is_active=is_active,
                    )
                )

        response = client.get("/api/restaurants")
        assert response.status_code == 200
        body = response.json()
        active_ids = [spec[0] for spec in restaurant_specs if spec[7]]
        expected_order = sorted(
            active_ids,
            key=lambda restaurant_id: next(
                (spec[1], restaurant_id)
                for spec in restaurant_specs
                if spec[0] == restaurant_id
            ),
        )
        assert [item["id"] for item in body["items"]] == expected_order
        assert body["total"] == 3
        assert body["limit"] == 20
        assert body["offset"] == 0

        first_page = client.get("/api/restaurants?limit=2")
        repeated_first_page = client.get("/api/restaurants?limit=2")
        second_page = client.get("/api/restaurants?limit=2&offset=2")
        assert [item["id"] for item in first_page.json()["items"]] == expected_order[:2]
        assert [item["id"] for item in repeated_first_page.json()["items"]] == expected_order[:2]
        assert [item["id"] for item in second_page.json()["items"]] == expected_order[2:]
        assert second_page.json()["total"] == 3

        assert client.get("/api/restaurants?city=Bengaluru").json()["total"] == 2
        assert client.get("/api/restaurants?cuisine=South%20Indian").json()["total"] == 2
        assert client.get("/api/restaurants?min_rating=4.5").json()["total"] == 1
        assert client.get("/api/restaurants?price_band=3").json()["total"] == 1
        assert client.get("/api/restaurants?available=true").json()["total"] == 2
        assert client.get("/api/restaurants?available=false").json()["total"] == 1
        combined = client.get(
            "/api/restaurants"
            "?city=Bengaluru&cuisine=South%20Indian&min_rating=4.5"
            "&price_band=2&available=true"
        )
        assert [item["id"] for item in combined.json()["items"]] == [restaurant_specs[0][0]]

        empty = client.get("/api/restaurants?cuisine=No%20Such%20Cuisine")
        assert empty.status_code == 200
        assert empty.json()["items"] == []
        assert empty.json()["total"] == 0

        active_detail = client.get(f"/api/restaurants/{restaurant_specs[0][0]}")
        assert active_detail.status_code == 200
        assert active_detail.json()["name"] == "Beta"
        assert client.get(f"/api/restaurants/{restaurant_specs[3][0]}").status_code == 404
        assert client.get("/api/restaurants/XXXX").status_code == 404
    finally:
        _delete_catalog(database, restaurant_ids)


def test_menu_filters_availability_allergens_and_restaurant_isolation(
    evaluator_integration_client,
    postgres_test_database,
):
    client, database = evaluator_integration_client
    restaurant_id = _new_restaurant_id()
    other_restaurant_id = _new_restaurant_id()
    inactive_restaurant_id = _new_restaurant_id()
    restaurant_ids = [restaurant_id, other_restaurant_id, inactive_restaurant_id]
    dishes = [
        _dish(
            restaurant_id,
            name="Dairy Jain Veg",
            veg_type="veg",
            jain_friendly=True,
            allergens=["dairy"],
            price="100.00",
            rating="4.80",
        ),
        _dish(
            restaurant_id,
            name="Peanut Veg",
            veg_type="veg",
            jain_friendly=False,
            allergens=["peanut"],
            price="150.00",
            rating="4.50",
        ),
        _dish(
            restaurant_id,
            name="Egg Dish",
            veg_type="egg",
            jain_friendly=False,
            allergens=["egg"],
            price="200.00",
            rating="4.90",
        ),
        _dish(
            restaurant_id,
            name="Shellfish Dish",
            veg_type="nonveg",
            jain_friendly=False,
            allergens=["shellfish"],
            price="250.00",
            rating="3.80",
        ),
        _dish(
            restaurant_id,
            name="Unavailable Veg",
            veg_type="veg",
            jain_friendly=True,
            allergens=["gluten"],
            price="90.00",
            rating="3.50",
            is_available=False,
        ),
        _dish(
            restaurant_id,
            name="Plain Jain Veg",
            veg_type="veg",
            jain_friendly=True,
            allergens=[],
            price="125.00",
            rating="4.70",
        ),
        _dish(
            other_restaurant_id,
            name="Other Restaurant Match",
            veg_type="veg",
            jain_friendly=True,
            allergens=[],
            price="50.00",
            rating="5.00",
        ),
    ]
    try:
        with database.session_factory.begin() as session:
            session.add_all(
                [
                    _restaurant(
                        restaurant_id,
                        name="Menu Test",
                        city="Bengaluru",
                        cuisine="Test",
                        rating="4.50",
                        price_band=2,
                    ),
                    _restaurant(
                        other_restaurant_id,
                        name="Other Menu Test",
                        city="Bengaluru",
                        cuisine="Test",
                        rating="4.50",
                        price_band=2,
                    ),
                    _restaurant(
                        inactive_restaurant_id,
                        name="Inactive Menu Test",
                        city="Bengaluru",
                        cuisine="Test",
                        rating="4.50",
                        price_band=2,
                        is_active=False,
                    ),
                    *dishes,
                ]
            )

        base_path = f"/api/restaurants/{restaurant_id}/menu"
        default_menu = client.get(base_path)
        assert default_menu.status_code == 200
        assert default_menu.json()["total"] == 5
        default_ids = {item["id"] for item in default_menu.json()["items"]}
        assert dishes[4].id not in default_ids
        assert dishes[6].id not in default_ids

        assert client.get(f"{base_path}?veg_type=veg").json()["total"] == 3
        assert client.get(f"{base_path}?jain_friendly=true").json()["total"] == 2
        assert client.get(
            f"{base_path}?exclude_allergens=peanut"
        ).json()["total"] == 4
        excluded_multiple = client.get(
            base_path,
            params=[
                ("exclude_allergens", "dairy"),
                ("exclude_allergens", "peanut"),
            ],
        )
        assert excluded_multiple.json()["total"] == 3
        assert client.get(f"{base_path}?max_price=125").json()["total"] == 2
        assert client.get(f"{base_path}?min_rating=4.7").json()["total"] == 3

        combined = client.get(
            base_path
            + "?veg_type=veg&jain_friendly=true&exclude_allergens=dairy"
            "&max_price=130&min_rating=4"
        )
        assert [item["name"] for item in combined.json()["items"]] == [
            "Plain Jain Veg"
        ]

        unavailable = client.get(f"{base_path}?available=false")
        assert unavailable.status_code == 200
        assert unavailable.json()["total"] == 1
        assert [item["name"] for item in unavailable.json()["items"]] == [
            "Unavailable Veg"
        ]
        explicitly_available = client.get(f"{base_path}?available=true")
        assert {
            item["id"] for item in explicitly_available.json()["items"]
        } == default_ids

        page_one = client.get(f"{base_path}?limit=2")
        page_two = client.get(f"{base_path}?limit=2&offset=2")
        assert page_one.json()["total"] == 5
        assert len(page_one.json()["items"]) == 2
        assert len(page_two.json()["items"]) == 2
        assert {
            item["id"] for item in page_one.json()["items"] + page_two.json()["items"]
        } <= default_ids

        empty = client.get(f"{base_path}?veg_type=nonveg&jain_friendly=true")
        assert empty.status_code == 200
        assert empty.json()["items"] == []
        assert empty.json()["total"] == 0

        assert (
            client.get(f"/api/restaurants/{inactive_restaurant_id}/menu").status_code
            == 404
        )
        assert client.get("/api/restaurants/XXXX/menu").status_code == 404
    finally:
        _delete_catalog(database, restaurant_ids)
