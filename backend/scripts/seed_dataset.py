from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = BACKEND_DIR.parent
DATA_DIR = REPOSITORY_ROOT / "data"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models import Dish, Restaurant

RESTAURANT_FIELDS = {
    "id",
    "name",
    "city",
    "cuisine",
    "description",
    "lat",
    "lng",
    "rating",
    "open_hours",
    "is_open",
    "price_band",
}
DISH_FIELDS = {
    "id",
    "restaurant_id",
    "name",
    "veg_type",
    "jain_friendly",
    "spice_level",
    "allergens",
    "price",
    "prep_minutes",
    "rating",
}
VEG_TYPES = {"veg", "egg", "nonveg"}
RESTAURANT_ID_PATTERN = re.compile(r"R\d{3}\Z")
DISH_ID_PATTERN = re.compile(r"D\d{4}\Z")
BATCH_SIZE = 500


class DatasetValidationError(ValueError):
    pass


@dataclass
class RecordCounts:
    inserted: int = 0
    updated: int = 0
    skipped: int = 0


@dataclass
class SeedSummary:
    restaurants: RecordCounts
    dishes: RecordCounts


def _read_json(path: Path) -> Any:
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Unable to read valid JSON from {path}: {exc}") from exc


def _require_record(
    record: Any,
    *,
    dataset: str,
    index: int,
    expected_fields: set[str],
) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DatasetValidationError(f"{dataset}[{index}] must be a JSON object")

    missing = expected_fields - record.keys()
    unexpected = record.keys() - expected_fields
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing fields: {', '.join(sorted(missing))}")
        if unexpected:
            details.append(f"unexpected fields: {', '.join(sorted(unexpected))}")
        raise DatasetValidationError(f"{dataset}[{index}]: {'; '.join(details)}")
    return record


def _require_text(
    value: Any,
    *,
    field: str,
    record_id: str,
    max_length: int | None = None,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{record_id}.{field} must be a non-empty string")
    if max_length is not None and len(value) > max_length:
        raise DatasetValidationError(
            f"{record_id}.{field} exceeds the maximum length of {max_length}"
        )
    return value


def _require_integer(value: Any, *, field: str, record_id: str) -> int:
    if type(value) is not int:
        raise DatasetValidationError(f"{record_id}.{field} must be an integer")
    return value


def _require_boolean(value: Any, *, field: str, record_id: str) -> bool:
    if type(value) is not bool:
        raise DatasetValidationError(f"{record_id}.{field} must be a boolean")
    return value


def _require_decimal(value: Any, *, field: str, record_id: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DatasetValidationError(f"{record_id}.{field} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise DatasetValidationError(f"{record_id}.{field} must be finite")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise DatasetValidationError(f"{record_id}.{field} is not a valid decimal") from exc


def validate_datasets(
    restaurant_records: Any,
    dish_records: Any,
    *,
    expected_restaurant_count: int = 120,
    expected_dish_count: int = 3000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not isinstance(restaurant_records, list):
        raise DatasetValidationError("restaurants.json must contain a JSON array")
    if not isinstance(dish_records, list):
        raise DatasetValidationError("dishes.json must contain a JSON array")
    if len(restaurant_records) != expected_restaurant_count:
        raise DatasetValidationError(
            f"Expected {expected_restaurant_count} restaurants, found {len(restaurant_records)}"
        )
    if len(dish_records) != expected_dish_count:
        raise DatasetValidationError(
            f"Expected {expected_dish_count} dishes, found {len(dish_records)}"
        )

    restaurants: list[dict[str, Any]] = []
    restaurant_ids: set[str] = set()
    for index, value in enumerate(restaurant_records):
        record = _require_record(
            value,
            dataset="restaurants",
            index=index,
            expected_fields=RESTAURANT_FIELDS,
        )
        restaurant_id = _require_text(record["id"], field="id", record_id=f"restaurants[{index}]")
        if not RESTAURANT_ID_PATTERN.fullmatch(restaurant_id):
            raise DatasetValidationError(f"{restaurant_id}.id must match R followed by 3 digits")
        if restaurant_id in restaurant_ids:
            raise DatasetValidationError(f"Duplicate restaurant ID: {restaurant_id}")
        restaurant_ids.add(restaurant_id)

        _require_text(record["name"], field="name", record_id=restaurant_id, max_length=200)
        _require_text(record["city"], field="city", record_id=restaurant_id, max_length=100)
        _require_text(record["cuisine"], field="cuisine", record_id=restaurant_id, max_length=100)
        _require_text(record["description"], field="description", record_id=restaurant_id)
        _require_text(record["open_hours"], field="open_hours", record_id=restaurant_id, max_length=32)
        latitude = _require_decimal(record["lat"], field="lat", record_id=restaurant_id)
        longitude = _require_decimal(record["lng"], field="lng", record_id=restaurant_id)
        rating = _require_decimal(record["rating"], field="rating", record_id=restaurant_id)
        price_band = _require_integer(record["price_band"], field="price_band", record_id=restaurant_id)
        is_open = _require_boolean(record["is_open"], field="is_open", record_id=restaurant_id)
        if not Decimal("-90") <= latitude <= Decimal("90"):
            raise DatasetValidationError(f"{restaurant_id}.lat must be between -90 and 90")
        if not Decimal("-180") <= longitude <= Decimal("180"):
            raise DatasetValidationError(f"{restaurant_id}.lng must be between -180 and 180")
        if not Decimal("0") <= rating <= Decimal("5"):
            raise DatasetValidationError(f"{restaurant_id}.rating must be between 0 and 5")
        if not 1 <= price_band <= 4:
            raise DatasetValidationError(f"{restaurant_id}.price_band must be between 1 and 4")
        restaurants.append(record)

    expected_restaurant_ids = {
        f"R{number:03d}" for number in range(1, expected_restaurant_count + 1)
    }
    if restaurant_ids != expected_restaurant_ids:
        raise DatasetValidationError("Restaurant IDs must cover the expected R001 sequence")

    dishes: list[dict[str, Any]] = []
    dish_ids: set[str] = set()
    for index, value in enumerate(dish_records):
        record = _require_record(
            value,
            dataset="dishes",
            index=index,
            expected_fields=DISH_FIELDS,
        )
        dish_id = _require_text(record["id"], field="id", record_id=f"dishes[{index}]")
        if not DISH_ID_PATTERN.fullmatch(dish_id):
            raise DatasetValidationError(f"{dish_id}.id must match D followed by 4 digits")
        if dish_id in dish_ids:
            raise DatasetValidationError(f"Duplicate dish ID: {dish_id}")
        dish_ids.add(dish_id)

        restaurant_id = _require_text(
            record["restaurant_id"],
            field="restaurant_id",
            record_id=dish_id,
        )
        if restaurant_id not in restaurant_ids:
            raise DatasetValidationError(
                f"{dish_id}.restaurant_id references unknown restaurant {restaurant_id}"
            )
        _require_text(record["name"], field="name", record_id=dish_id, max_length=200)
        veg_type = _require_text(record["veg_type"], field="veg_type", record_id=dish_id)
        if veg_type not in VEG_TYPES:
            raise DatasetValidationError(
                f"{dish_id}.veg_type must be one of {', '.join(sorted(VEG_TYPES))}"
            )
        _require_boolean(record["jain_friendly"], field="jain_friendly", record_id=dish_id)
        spice_level = _require_integer(record["spice_level"], field="spice_level", record_id=dish_id)
        prep_minutes = _require_integer(record["prep_minutes"], field="prep_minutes", record_id=dish_id)
        price = _require_decimal(record["price"], field="price", record_id=dish_id)
        rating = _require_decimal(record["rating"], field="rating", record_id=dish_id)
        allergens = record["allergens"]
        if not isinstance(allergens, list) or any(
            not isinstance(allergen, str)
            or not allergen.strip()
            or len(allergen) > 100
            for allergen in allergens
        ):
            raise DatasetValidationError(
                f"{dish_id}.allergens must be an array of non-empty strings up to 100 characters"
            )
        if not 0 <= spice_level <= 5:
            raise DatasetValidationError(f"{dish_id}.spice_level must be between 0 and 5")
        if prep_minutes < 0:
            raise DatasetValidationError(f"{dish_id}.prep_minutes cannot be negative")
        if price < 0:
            raise DatasetValidationError(f"{dish_id}.price cannot be negative")
        if not Decimal("0") <= rating <= Decimal("5"):
            raise DatasetValidationError(f"{dish_id}.rating must be between 0 and 5")
        dishes.append(record)

    expected_dish_ids = {f"D{number:04d}" for number in range(1, expected_dish_count + 1)}
    if dish_ids != expected_dish_ids:
        raise DatasetValidationError("Dish IDs must cover the expected D0001 sequence")

    return restaurants, dishes


def load_and_validate_datasets(
    data_dir: Path = DATA_DIR,
    *,
    expected_restaurant_count: int = 120,
    expected_dish_count: int = 3000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return validate_datasets(
        _read_json(data_dir / "restaurants.json"),
        _read_json(data_dir / "dishes.json"),
        expected_restaurant_count=expected_restaurant_count,
        expected_dish_count=expected_dish_count,
    )


def _restaurant_values(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "name": record["name"],
        "city": record["city"],
        "cuisine": record["cuisine"],
        "description": record["description"],
        "lat": _require_decimal(record["lat"], field="lat", record_id=record["id"]),
        "lng": _require_decimal(record["lng"], field="lng", record_id=record["id"]),
        "rating": _require_decimal(record["rating"], field="rating", record_id=record["id"]),
        "open_hours": record["open_hours"],
        "is_open": record["is_open"],
        "price_band": record["price_band"],
    }


def _dish_values(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": record["id"],
        "restaurant_id": record["restaurant_id"],
        "name": record["name"],
        "price": _require_decimal(record["price"], field="price", record_id=record["id"]),
        "veg_type": record["veg_type"],
        "jain_friendly": record["jain_friendly"],
        "spice_level": record["spice_level"],
        "allergens": list(record["allergens"]),
        "prep_minutes": record["prep_minutes"],
        "rating": _require_decimal(record["rating"], field="rating", record_id=record["id"]),
        "is_vegetarian": record["veg_type"] == "veg",
    }


def _chunks(items: list[dict[str, Any]], size: int = BATCH_SIZE):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _seed_records(
    session: Session,
    model: type[Restaurant] | type[Dish],
    rows: list[dict[str, Any]],
    *,
    insert_defaults: dict[str, Any],
) -> RecordCounts:
    counts = RecordCounts()
    update_fields = set(rows[0]) - {"id"} if rows else set()
    for batch in _chunks(rows):
        values = [
            {**row, **insert_defaults}
            for row in batch
        ]
        statement = (
            pg_insert(model)
            .values(values)
            .on_conflict_do_nothing(index_elements=[model.id])
            .returning(model.id)
        )
        inserted_ids = set(session.execute(statement).scalars())
        batch_ids = [row["id"] for row in batch]
        persisted = session.scalars(select(model).where(model.id.in_(batch_ids))).all()
        persisted_by_id = {record.id: record for record in persisted}

        for row in batch:
            record_id = row["id"]
            if record_id in inserted_ids:
                counts.inserted += 1
                continue
            existing = persisted_by_id.get(record_id)
            if existing is None:
                raise RuntimeError(f"Record {record_id} disappeared during seeding")
            changes = {
                field: value
                for field, value in row.items()
                if field in update_fields and getattr(existing, field) != value
            }
            if changes:
                for field, value in changes.items():
                    setattr(existing, field, value)
                counts.updated += 1
            else:
                counts.skipped += 1
    return counts


def seed_database(
    restaurants: list[dict[str, Any]],
    dishes: list[dict[str, Any]],
) -> SeedSummary:
    restaurant_rows = [_restaurant_values(record) for record in restaurants]
    dish_rows = [_dish_values(record) for record in dishes]

    with SessionLocal() as session:
        with session.begin():
            restaurant_counts = _seed_records(
                session,
                Restaurant,
                restaurant_rows,
                insert_defaults={"is_active": True},
            )
            dish_counts = _seed_records(
                session,
                Dish,
                dish_rows,
                insert_defaults={"is_available": True},
            )
    return SeedSummary(restaurant_counts, dish_counts)


def _print_summary(summary: SeedSummary) -> None:
    print(
        "Restaurants: "
        f"inserted={summary.restaurants.inserted}, "
        f"updated={summary.restaurants.updated}, "
        f"skipped={summary.restaurants.skipped}"
    )
    print(
        "Dishes: "
        f"inserted={summary.dishes.inserted}, "
        f"updated={summary.dishes.updated}, "
        f"skipped={summary.dishes.skipped}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed restaurant and dish catalog data")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="validate the JSON files without connecting to the database",
    )
    args = parser.parse_args()

    restaurants, dishes = load_and_validate_datasets()
    print(
        f"Validated {len(restaurants)} restaurants and {len(dishes)} dishes; "
        "all dish restaurant references are valid."
    )
    if args.validate_only:
        return

    _print_summary(seed_database(restaurants, dishes))


if __name__ == "__main__":
    main()
