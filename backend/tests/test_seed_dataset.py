import sys
from decimal import Decimal
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.seed_dataset import (
    DatasetValidationError,
    _dish_values,
    _restaurant_values,
    load_and_validate_datasets,
    validate_datasets,
)


def _restaurant(restaurant_id: str = "R001") -> dict:
    return {
        "id": restaurant_id,
        "name": "Sample Kitchen",
        "city": "Bengaluru",
        "cuisine": "South Indian",
        "description": "Sample description",
        "lat": 12.9,
        "lng": 77.6,
        "rating": 4.5,
        "open_hours": "10:00-23:00",
        "is_open": True,
        "price_band": 2,
    }


def _dish(dish_id: str = "D0001", restaurant_id: str = "R001") -> dict:
    return {
        "id": dish_id,
        "restaurant_id": restaurant_id,
        "name": "Sample Dish",
        "veg_type": "veg",
        "jain_friendly": True,
        "spice_level": 0,
        "allergens": ["dairy"],
        "price": 125,
        "prep_minutes": 10,
        "rating": 4.2,
    }


def test_real_datasets_validate_and_reference_known_restaurants():
    restaurants, dishes = load_and_validate_datasets()

    assert len(restaurants) == 120
    assert len(dishes) == 3000
    assert {dish["restaurant_id"] for dish in dishes} <= {
        restaurant["id"] for restaurant in restaurants
    }


def test_validation_rejects_missing_fields():
    restaurant = _restaurant()
    del restaurant["open_hours"]

    with pytest.raises(DatasetValidationError, match="missing fields: open_hours"):
        validate_datasets([restaurant], [_dish()], expected_restaurant_count=1, expected_dish_count=1)


def test_validation_rejects_unknown_restaurant_reference():
    with pytest.raises(DatasetValidationError, match="unknown restaurant R999"):
        validate_datasets(
            [_restaurant()],
            [_dish(restaurant_id="R999")],
            expected_restaurant_count=1,
            expected_dish_count=1,
        )


def test_mapping_preserves_ids_and_dataset_fields():
    restaurant = _restaurant()
    dish = _dish()

    mapped_restaurant = _restaurant_values(restaurant)
    mapped_dish = _dish_values(dish)

    assert mapped_restaurant["id"] == "R001"
    assert mapped_restaurant["lat"] == Decimal("12.9")
    assert mapped_dish["id"] == "D0001"
    assert mapped_dish["restaurant_id"] == "R001"
    assert mapped_dish["price"] == Decimal("125")
    assert mapped_dish["spice_level"] == 0
    assert mapped_dish["is_vegetarian"] is True
