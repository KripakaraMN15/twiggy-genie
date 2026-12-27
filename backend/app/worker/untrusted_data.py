"""Validated model-facing projections for untrusted tool results.

Canonical durable ledger payloads are not modified by this module. Every provider
handoff gets a separately validated, bounded projection or a fixed safe error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Any, get_args, get_origin

from pydantic import BaseModel, TypeAdapter, ValidationError

from app.schemas.cart import CartResponse
from app.schemas.catalog import DishRead, RestaurantListResponse, RestaurantMenuResponse, RestaurantRead
from app.schemas.orders import OrderPreviewResponse, OrderRead

MAX_MODEL_TOOL_RESULT_BYTES = 32 * 1024
MAX_MODEL_TOOL_NESTING_DEPTH = 12
MAX_MODEL_TOOL_COLLECTION_LENGTH = 100
MAX_MODEL_TOOL_OBJECT_KEYS = 64
MAX_MODEL_TOOL_IDENTIFIER_LENGTH = 128
MAX_RAW_MODEL_TOOL_RESULT_BYTES = 1024 * 1024
MAX_RAW_CATALOG_PAGE_ITEMS = 10_000
MAX_SEARCH_RESTAURANTS_LIMIT = 50
MAX_MENU_ITEMS_LIMIT = 50
MAX_CATALOG_PAGE_REQUEST_LIMIT = 50
MAX_RESTAURANT_NAME_LENGTH = 200
MAX_DISH_NAME_LENGTH = 200
MAX_CATALOG_DESCRIPTION_LENGTH = 1000
MAX_CATALOG_SHORT_TEXT_LENGTH = 300
MAX_CATALOG_ALLERGENS = 50
MAX_CATALOG_TEXT_LENGTH = MAX_CATALOG_DESCRIPTION_LENGTH

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_RESTAURANT_ID_RE = re.compile(r"^[A-Za-z0-9]{4}$")
_DISH_ID_RE = re.compile(r"^[A-Za-z0-9]{5}$")


def _sanitize_text(value: str | None, maximum: int) -> str | None:
    if value is None:
        return None
    cleaned = _CONTROL_RE.sub("", value).strip()
    return cleaned if len(cleaned) <= maximum else cleaned[: maximum - 3].rstrip() + "..."


class ModelToolResultError(ValueError):
    """Tool output cannot safely be represented to a model."""


_MODELS: dict[str, type[BaseModel]] = {
    "search_restaurants": RestaurantListResponse,
    "get_menu": RestaurantMenuResponse,
    "add_to_cart": CartResponse,
    "view_cart": CartResponse,
    "preview_order": OrderPreviewResponse,
    "place_order": OrderRead,
    "track_order": OrderRead,
    "cancel_order": OrderRead,
}


def sanitize_catalog_string(value: str | None, max_length: int = MAX_CATALOG_TEXT_LENGTH) -> str | None:
    """Remove control/bidi marks and bound presentation text; retain its meaning."""
    if value is None:
        return None
    cleaned = _CONTROL_RE.sub("", value).strip()
    return cleaned if len(cleaned) <= max_length else cleaned[: max_length - 3].rstrip() + "..."


def _check_shape(
    value: Any,
    depth: int = 0,
    *,
    allow_top_catalog_page: bool = False,
) -> None:
    if depth > MAX_MODEL_TOOL_NESTING_DEPTH:
        raise ModelToolResultError("Tool result nesting limit exceeded.")
    if isinstance(value, Mapping):
        if len(value) > MAX_MODEL_TOOL_COLLECTION_LENGTH and not (
            allow_top_catalog_page and depth == 1 and len(value) <= MAX_RAW_CATALOG_PAGE_ITEMS
        ):
            raise ModelToolResultError("Tool result object limit exceeded.")
        for key, child in value.items():
            if not isinstance(key, str) or len(key) > MAX_MODEL_TOOL_IDENTIFIER_LENGTH:
                raise ModelToolResultError("Tool result key is invalid.")
            if allow_top_catalog_page and depth == 0 and key == "items" and isinstance(child, list):
                if len(child) > MAX_RAW_CATALOG_PAGE_ITEMS:
                    raise ModelToolResultError("Tool result page exceeds the raw item limit.")
                for item in child:
                    _check_shape(item, depth + 2)
            else:
                _check_shape(child, depth + 1)
    elif isinstance(value, (list, tuple)):
        if len(value) > MAX_MODEL_TOOL_COLLECTION_LENGTH:
            raise ModelToolResultError("Tool result collection limit exceeded.")
        for child in value:
            _check_shape(child, depth + 1)
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ModelToolResultError("Tool result contained a non-finite number.")
    elif value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, str) and len(value) > MAX_MODEL_TOOL_RESULT_BYTES:
            raise ModelToolResultError("Tool result string limit exceeded.")
    else:
        raise ModelToolResultError("Tool result contained an unsupported value.")


def _check_raw_payload_size(
    payload: Mapping[str, Any], *, allow_top_catalog_page: bool = False
) -> None:
    """Reject oversized JSON-compatible inputs before schema traversal/validation."""
    remaining = MAX_RAW_MODEL_TOOL_RESULT_BYTES

    def consume(value: Any, depth: int) -> None:
        nonlocal remaining
        if depth > MAX_MODEL_TOOL_NESTING_DEPTH:
            raise ModelToolResultError("Tool result nesting limit exceeded.")
        if isinstance(value, Mapping):
            if len(value) > MAX_MODEL_TOOL_OBJECT_KEYS:
                raise ModelToolResultError("Tool result object limit exceeded.")
            remaining -= 2  # braces
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ModelToolResultError("Tool result key is invalid.")
                consume(key, depth + 1)
                remaining -= 1  # colon
                if allow_top_catalog_page and depth == 0 and key == "items" and isinstance(child, list):
                    if len(child) > MAX_RAW_CATALOG_PAGE_ITEMS:
                        raise ModelToolResultError("Tool result page exceeds the raw item limit.")
                    remaining -= 2  # page array brackets
                    for item in child:
                        consume(item, depth + 2)
                        remaining -= 1
                        if remaining < 0:
                            raise ModelToolResultError("Tool result exceeded the raw payload size limit.")
                else:
                    consume(child, depth + 1)
                remaining -= 1  # comma (conservative on the final item)
                if remaining < 0:
                    raise ModelToolResultError("Tool result exceeded the raw payload size limit.")
        elif isinstance(value, (list, tuple)):
            if len(value) > MAX_MODEL_TOOL_OBJECT_KEYS and not (
                allow_top_catalog_page and depth == 1 and len(value) <= MAX_RAW_CATALOG_PAGE_ITEMS
            ):
                raise ModelToolResultError("Tool result collection limit exceeded.")
            remaining -= 2  # brackets
            for child in value:
                consume(child, depth + 1)
                remaining -= 1  # comma (conservative on the final item)
                if remaining < 0:
                    raise ModelToolResultError("Tool result exceeded the raw payload size limit.")
        else:
            if isinstance(value, str) and len(value) > MAX_RAW_MODEL_TOOL_RESULT_BYTES:
                raise ModelToolResultError("Tool result exceeded the raw payload size limit.")
            try:
                if isinstance(value, Decimal):
                    encoded = json.dumps(str(value), ensure_ascii=True, separators=(",", ":"))
                else:
                    encoded = json.dumps(
                        value,
                        ensure_ascii=True,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
            except (TypeError, ValueError, OverflowError, RecursionError):
                raise ModelToolResultError("Tool result was not safely serializable.") from None
            remaining -= len(encoded.encode("utf-8"))
            if remaining < 0:
                raise ModelToolResultError("Tool result exceeded the raw payload size limit.")

    consume(payload, 0)


def _bounded_page_projection(
    result: dict[str, Any], *, maximum_items: int
) -> dict[str, Any]:
    """Fit a page to model context and explicitly mark omitted page records."""
    items = result.get("items")
    if not isinstance(items, list) or len(items) > MAX_MODEL_TOOL_COLLECTION_LENGTH:
        raise ModelToolResultError("Tool result page exceeded the tool contract limit.")
    original_count = len(items)
    candidate = dict(result)
    requested_limit = result.get("limit", maximum_items)
    already_truncated = result.get("truncated") is True
    if original_count > requested_limit:
        raise ModelToolResultError("Tool returned more catalog items than its requested page limit.")
    maximum_included = min(original_count, maximum_items, requested_limit)
    for included_count in range(maximum_included, -1, -1):
        candidate["items"] = items[:included_count]
        was_truncated = included_count < original_count or already_truncated
        if was_truncated:
            candidate["truncated"] = True
            candidate["has_more"] = True
            candidate["next_offset"] = result.get("offset", 0) + included_count
        encoded = json.dumps(
            candidate,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=str,
        )
        if len(encoded.encode("utf-8")) <= MAX_MODEL_TOOL_RESULT_BYTES:
            return json.loads(encoded)
    raise ModelToolResultError("Tool result pagination metadata exceeded the model input size limit.")


def _reject_unknown(value: Any, model: type[BaseModel]) -> None:
    if not isinstance(value, Mapping):
        return
    if set(value) - set(model.model_fields):
        raise ModelToolResultError("Tool result contained unexpected fields.")
    for name, field in model.model_fields.items():
        if name not in value or value[name] is None:
            continue
        annotation = field.annotation
        origin, args = get_origin(annotation), get_args(annotation)
        if origin is list:
            if not isinstance(value[name], list):
                raise ModelToolResultError("Tool result contained a malformed collection.")
            item_type = args[0] if args else Any
            if isinstance(item_type, type) and issubclass(item_type, BaseModel):
                for item in value[name]:
                    _reject_unknown(item, item_type)
        else:
            nested_models = []
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                nested_models.append(annotation)
            nested_models.extend(arg for arg in args if isinstance(arg, type) and issubclass(arg, BaseModel))
            for nested in nested_models:
                _reject_unknown(value[name], nested)


def _sanitize_restaurant(item: dict[str, Any]) -> None:
    for key, maximum in (("name", MAX_RESTAURANT_NAME_LENGTH), ("description", MAX_CATALOG_DESCRIPTION_LENGTH), ("cuisine", MAX_CATALOG_SHORT_TEXT_LENGTH), ("city", MAX_CATALOG_SHORT_TEXT_LENGTH), ("address", MAX_CATALOG_SHORT_TEXT_LENGTH), ("open_hours", MAX_CATALOG_SHORT_TEXT_LENGTH)):
        item[key] = sanitize_catalog_string(item[key], maximum)


def _sanitize_partial_restaurant(item: dict[str, Any]) -> None:
    for key, maximum in (
        ("name", MAX_RESTAURANT_NAME_LENGTH),
        ("description", MAX_CATALOG_DESCRIPTION_LENGTH),
        ("cuisine", MAX_CATALOG_SHORT_TEXT_LENGTH),
        ("city", MAX_CATALOG_SHORT_TEXT_LENGTH),
        ("address", MAX_CATALOG_SHORT_TEXT_LENGTH),
        ("open_hours", MAX_CATALOG_SHORT_TEXT_LENGTH),
    ):
        if key in item:
            item[key] = sanitize_catalog_string(item[key], maximum)


def _sanitize_dish(item: dict[str, Any]) -> None:
    item["name"] = sanitize_catalog_string(item["name"], MAX_DISH_NAME_LENGTH)
    item["description"] = sanitize_catalog_string(item["description"], MAX_CATALOG_DESCRIPTION_LENGTH)
    item["category"] = sanitize_catalog_string(item["category"], MAX_CATALOG_SHORT_TEXT_LENGTH)
    allergens = item["allergens"]
    if not isinstance(allergens, list) or len(allergens) > MAX_CATALOG_ALLERGENS or any(
        not isinstance(a, str)
        or not a.strip()
        or _CONTROL_RE.search(a)
        or len(a) > MAX_CATALOG_SHORT_TEXT_LENGTH
        for a in allergens
    ):
        raise ModelToolResultError("Tool result contained incomplete allergen metadata.")


def _sanitize_partial_dish(item: dict[str, Any]) -> None:
    for key, maximum in (
        ("name", MAX_DISH_NAME_LENGTH),
        ("description", MAX_CATALOG_DESCRIPTION_LENGTH),
        ("category", MAX_CATALOG_SHORT_TEXT_LENGTH),
    ):
        if key in item:
            item[key] = sanitize_catalog_string(item[key], maximum)


_PRESENTATION_TEXT_LIMITS = {
    "name": MAX_RESTAURANT_NAME_LENGTH,
    "dish_name": MAX_DISH_NAME_LENGTH,
    "description": MAX_CATALOG_DESCRIPTION_LENGTH,
    "cuisine": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "city": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "address": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "open_hours": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "category": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "recipient_name": MAX_RESTAURANT_NAME_LENGTH,
    "phone": 50,
    "address_line_1": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "address_line_2": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "state": MAX_CATALOG_SHORT_TEXT_LENGTH,
    "postal_code": 30,
    "country": 100,
    "delivery_instructions": MAX_CATALOG_DESCRIPTION_LENGTH,
    "notes": MAX_CATALOG_DESCRIPTION_LENGTH,
}

_SAFETY_METADATA_FIELDS = {
    "allergens",
    "veg_type",
    "jain_friendly",
    "is_vegetarian",
    "is_available",
    "is_open",
}


def _validate_model_semantics(
    model: type[BaseModel],
    value: Mapping[str, Any],
    *,
    require_model_identifier: bool = False,
) -> None:
    """Recursively enforce domain identifier rules for every schema model node."""
    if model is RestaurantRead:
        restaurant_id = value.get("id")
        if "id" in value and (
            not isinstance(restaurant_id, str) or not _RESTAURANT_ID_RE.fullmatch(restaurant_id)
        ):
            raise ModelToolResultError("Tool result contained an invalid restaurant identifier.")
        if require_model_identifier and "id" not in value:
            raise ModelToolResultError("Tool result contained an invalid restaurant identifier.")
    elif model is DishRead:
        dish_id = value.get("id")
        if "id" in value and (
            not isinstance(dish_id, str) or not _DISH_ID_RE.fullmatch(dish_id)
        ):
            raise ModelToolResultError("Tool result contained an invalid dish identifier.")
        if require_model_identifier and "id" not in value:
            raise ModelToolResultError("Tool result contained an invalid dish identifier.")
        restaurant_id = value.get("restaurant_id")
        if "restaurant_id" in value and (
            not isinstance(restaurant_id, str) or not _RESTAURANT_ID_RE.fullmatch(restaurant_id)
        ):
            raise ModelToolResultError("Tool result contained an invalid restaurant identifier.")
        if "allergens" not in value:
            raise ModelToolResultError("Tool result contained incomplete allergen metadata.")
        allergens = value["allergens"]
        if not isinstance(allergens, list) or len(allergens) > MAX_CATALOG_ALLERGENS or any(
            not isinstance(allergen, str)
            or not allergen.strip()
            or _CONTROL_RE.search(allergen)
            or len(allergen) > MAX_CATALOG_SHORT_TEXT_LENGTH
            for allergen in allergens
        ):
            raise ModelToolResultError("Tool result contained incomplete allergen metadata.")

    for name, child in value.items():
        if name == "dish_id" and (
            not isinstance(child, str) or not _DISH_ID_RE.fullmatch(child)
        ):
            raise ModelToolResultError("Tool result contained an invalid dish identifier.")
        if name == "restaurant_id" and (
            not isinstance(child, str) or not _RESTAURANT_ID_RE.fullmatch(child)
        ):
            raise ModelToolResultError("Tool result contained an invalid restaurant identifier.")

        field = model.model_fields.get(name)
        if field is None or child is None:
            continue
        annotation = field.annotation
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
        args = get_args(annotation)
        nested_models = []
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            nested_models.append(annotation)
        nested_models.extend(
            arg for arg in args if isinstance(arg, type) and issubclass(arg, BaseModel)
        )
        if not nested_models:
            continue
        nested_model = nested_models[0]
        if get_origin(annotation) is list:
            if not isinstance(child, list):
                raise ModelToolResultError("Tool result contained a malformed collection.")
            for item in child:
                if not isinstance(item, Mapping):
                    raise ModelToolResultError("Tool result contained a malformed object.")
                _validate_model_semantics(
                    nested_model,
                    item,
                )
        else:
            if not isinstance(child, Mapping):
                raise ModelToolResultError("Tool result contained a malformed object.")
            _validate_model_semantics(
                nested_model,
                child,
            )


def _apply_model_field_sanitization(model: type[BaseModel], value: dict[str, Any]) -> None:
    """Visit schema-declared fields recursively, including lists of nested objects."""
    for name, child in tuple(value.items()):
        if child is None:
            continue
        field = model.model_fields.get(name)
        if field is None:
            continue
        annotation = field.annotation
        if get_origin(annotation) is Annotated:
            annotation = get_args(annotation)[0]
        args = get_args(annotation)
        nested_models = []
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            nested_models.append(annotation)
        nested_models.extend(
            arg for arg in args if isinstance(arg, type) and issubclass(arg, BaseModel)
        )
        if nested_models:
            nested_model = nested_models[0]
            if get_origin(annotation) is list:
                for item in child:
                    if isinstance(item, dict):
                        _apply_model_field_sanitization(nested_model, item)
            elif isinstance(child, dict):
                _apply_model_field_sanitization(nested_model, child)
            continue
        if not isinstance(child, str) or name in _SAFETY_METADATA_FIELDS or name in {
            "id", "dish_id", "restaurant_id", "confirmation_token"
        }:
            continue
        if name not in _PRESENTATION_TEXT_LIMITS and name not in {"name", "dish_name"}:
            continue
        if name in {"name", "dish_name"}:
            maximum = MAX_RESTAURANT_NAME_LENGTH if model is RestaurantRead else MAX_DISH_NAME_LENGTH
        else:
            maximum = _PRESENTATION_TEXT_LIMITS.get(name, MAX_CATALOG_DESCRIPTION_LENGTH)
        value[name] = sanitize_catalog_string(child, maximum)


def _validate_partial_value(annotation: Any, value: Any, *, field_name: str) -> Any:
    """Strictly validate one present schema field, recursively permitting partial models."""
    declared_annotation = annotation
    if get_origin(annotation) is Annotated:
        annotation, *_metadata = get_args(annotation)
    if value is None:
        if type(None) in get_args(annotation) or annotation is Any:
            return None
        raise ModelToolResultError("Tool result contained null for a required field.")

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is list:
        if not isinstance(value, list):
            raise ModelToolResultError("Tool result contained a malformed collection.")
        item_annotation = args[0] if args else Any
        return [
            _validate_partial_value(item_annotation, item, field_name=field_name)
            for item in value
        ]

    model_types = []
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        model_types.append(annotation)
    model_types.extend(
        arg for arg in args if isinstance(arg, type) and issubclass(arg, BaseModel)
    )
    if model_types:
        if not isinstance(value, Mapping):
            raise ModelToolResultError("Tool result contained a malformed object.")
        model = model_types[0]
        if set(value) - set(model.model_fields):
            raise ModelToolResultError("Tool result contained unexpected fields.")
        result = {
            key: _validate_partial_value(
                (
                    Annotated[
                        model.model_fields[key].annotation,
                        *model.model_fields[key].metadata,
                    ]
                    if model.model_fields[key].metadata
                    else model.model_fields[key].annotation
                ),
                child,
                field_name=key,
            )
            for key, child in value.items()
        }
        _validate_model_semantics(
            model,
            result,
            require_model_identifier=model in {RestaurantRead, DishRead},
        )
        return result

    try:
        encoded = json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)
        validated = TypeAdapter(declared_annotation).validate_json(encoded, strict=True)
    except (ValidationError, TypeError, ValueError, OverflowError):
        raise ModelToolResultError("Tool result field did not match its schema.") from None

    if isinstance(validated, str):
        if field_name == "allergens" and (
            not validated.strip()
            or _CONTROL_RE.search(validated)
            or len(validated) > MAX_CATALOG_SHORT_TEXT_LENGTH
        ):
            raise ModelToolResultError("Tool result contained incomplete allergen metadata.")
        maximum = _PRESENTATION_TEXT_LIMITS.get(field_name)
        if maximum is not None:
            validated = sanitize_catalog_string(validated, maximum)

    if isinstance(validated, Decimal):
        if not validated.is_finite():
            raise ModelToolResultError("Tool result contained a non-finite number.")
        minimum, maximum = {
            "lat": (Decimal("-90"), Decimal("90")),
            "lng": (Decimal("-180"), Decimal("180")),
            "price": (Decimal("0"), None),
            "unit_price": (Decimal("0"), None),
            "line_total": (Decimal("0"), None),
            "subtotal": (Decimal("0"), None),
            "total": (Decimal("0"), None),
            "latitude": (Decimal("-90"), Decimal("90")),
            "longitude": (Decimal("-180"), Decimal("180")),
        }.get(field_name, (None, None))
        if (minimum is not None and validated < minimum) or (
            maximum is not None and validated > maximum
        ):
            raise ModelToolResultError("Tool result number was outside its allowed range.")

    if field_name in {"price_band", "spice_level", "prep_minutes", "quantity", "item_count"}:
        if isinstance(validated, bool) or not isinstance(validated, int):
            raise ModelToolResultError("Tool result count did not match its schema.")
        if field_name == "price_band" and not 1 <= validated <= 4:
            raise ModelToolResultError("Tool result price band was outside its allowed range.")
        if field_name == "spice_level" and not 0 <= validated <= 5:
            raise ModelToolResultError("Tool result spice level was outside its allowed range.")
        if field_name == "prep_minutes" and validated < 0:
            raise ModelToolResultError("Tool result preparation time was invalid.")
        if field_name in {"quantity", "item_count"} and validated < (1 if field_name == "quantity" else 0):
            raise ModelToolResultError("Tool result count was outside its allowed range.")

    if isinstance(validated, Decimal):
        return validated
    return validated


def _validate_partial_model_fields(
    value: Mapping[str, Any], model: type[BaseModel]
) -> dict[str, Any]:
    if set(value) - set(model.model_fields):
        raise ModelToolResultError("Tool result contained unexpected fields.")
    result: dict[str, Any] = {}
    for name, raw in value.items():
        field = model.model_fields[name]
        annotation = Annotated[field.annotation, *field.metadata] if field.metadata else field.annotation
        result[name] = _validate_partial_value(annotation, raw, field_name=name)
    _validate_model_semantics(
        model,
        result,
        require_model_identifier=model in {RestaurantRead, DishRead},
    )
    _apply_model_field_sanitization(model, result)
    if model in {RestaurantRead, DishRead} and result.get("rating") is not None:
        rating = result["rating"]
        if not isinstance(rating, Decimal) or not Decimal("0") <= rating <= Decimal("5"):
            raise ModelToolResultError("Tool result rating was outside its allowed range.")
    return result


def _validate_partial_envelope(
    payload: Mapping[str, Any], *, item_model: type[BaseModel], maximum_items: int
) -> dict[str, Any] | None:
    try:
        if not isinstance(payload.get("items"), list):
            return None
        _check_raw_payload_size(payload, allow_top_catalog_page=True)
        _check_shape(payload, allow_top_catalog_page=True)
        page: dict[str, Any] = {}
        for name in ("total", "limit", "offset"):
            if name in payload:
                value = _validate_partial_value(int, payload[name], field_name=name)
                if value < 0 or (
                    name == "limit" and not 1 <= value <= MAX_CATALOG_PAGE_REQUEST_LIMIT
                ):
                    return None
                page[name] = value
        if any(name in page for name in ("total", "limit", "offset")) and not all(
            name in page for name in ("total", "limit", "offset")
        ):
            return None

        offset = page.get("offset", 0)
        next_offset = payload.get("next_offset")
        supplied_truncation = any(
            name in payload for name in ("truncated", "has_more", "next_offset")
        )
        if supplied_truncation and (
            payload.get("truncated") is not True
            or payload.get("has_more") is not True
            or isinstance(next_offset, bool)
            or not isinstance(next_offset, int)
            or next_offset != offset + len(payload["items"])
        ):
            return None

        validated_items = []
        for raw_item in payload["items"]:
            if not isinstance(raw_item, Mapping):
                return None
            validated_items.append(_validate_partial_model_fields(raw_item, item_model))

        requested_limit = page.get("limit", maximum_items)
        if len(validated_items) > requested_limit:
            return None
        if "total" in page and page["total"] < offset + len(validated_items):
            return None

        page["items"] = validated_items
        if "offset" in page:
            page["offset"] = offset
        if supplied_truncation:
            page.update(truncated=True, has_more=True, next_offset=next_offset)

        projected = _bounded_page_projection(page, maximum_items=maximum_items)
        _check_shape(projected)
        encoded = json.dumps(
            projected, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        if len(encoded.encode("utf-8")) > MAX_MODEL_TOOL_RESULT_BYTES:
            return None
        return json.loads(encoded)
    except (ModelToolResultError, TypeError, ValueError, OverflowError):
        return None


def normalize_model_tool_result(tool_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate, allowlist, sanitize, and size-bound one tool result."""
    model = _MODELS.get(tool_name)
    if model is None or not isinstance(payload, Mapping):
        raise ModelToolResultError("Unsupported or malformed tool result.")
    allowed_projection_markers = {"truncated", "has_more", "next_offset"}
    marker_payload: dict[str, Any] = {}
    if tool_name in {"search_restaurants", "get_menu"} and allowed_projection_markers.intersection(payload):
        marker_payload = {key: payload[key] for key in allowed_projection_markers if key in payload}
        if (
            not allowed_projection_markers.issubset(marker_payload)
            or marker_payload.get("truncated") is not True
            or marker_payload.get("has_more") is not True
            or isinstance(marker_payload.get("next_offset"), bool)
            or not isinstance(marker_payload.get("next_offset"), int)
            or marker_payload["next_offset"] < 0
        ):
            raise ModelToolResultError("Tool result pagination marker was invalid.")

    is_catalog_page = tool_name in {"search_restaurants", "get_menu"}
    if marker_payload:
        items = payload.get("items")
        offset = payload.get("offset", 0)
        if (
            not isinstance(items, list)
            or isinstance(offset, bool)
            or not isinstance(offset, int)
            or marker_payload["next_offset"] < offset + len(items)
        ):
            raise ModelToolResultError("Tool result pagination marker was inconsistent.")
        if marker_payload["next_offset"] > offset + len(items):
            raise ModelToolResultError("Tool result pagination marker skipped missing records.")

    schema_payload = {key: value for key, value in payload.items() if key not in allowed_projection_markers}
    _check_raw_payload_size(schema_payload, allow_top_catalog_page=is_catalog_page)
    canonical = dict(payload)
    _check_shape(canonical, allow_top_catalog_page=is_catalog_page)
    if marker_payload:
        canonical = {
            key: value for key, value in canonical.items() if key not in allowed_projection_markers
        }
    _reject_unknown(canonical, model)
    try:
        if tool_name in {"search_restaurants", "get_menu"}:
            item_model = RestaurantRead if tool_name == "search_restaurants" else DishRead
            normalized_items = [
                _validate_partial_model_fields(item, item_model)
                for item in canonical["items"]
            ]
            result = {**canonical, "items": normalized_items}
            for field_name in ("total", "limit", "offset"):
                if field_name not in result:
                    continue
                result[field_name] = _validate_partial_value(
                    int, result[field_name], field_name=field_name
                )
                if result[field_name] < 0 or (
                    field_name == "limit"
                    and result[field_name] > MAX_CATALOG_PAGE_REQUEST_LIMIT
                ):
                    raise ModelToolResultError("Tool result pagination metadata was invalid.")
            if "limit" in result and len(result["items"]) > result["limit"] and not marker_payload:
                raise ModelToolResultError("Tool result pagination metadata was invalid.")
        else:
            validated = TypeAdapter(model).validate_json(
                json.dumps(canonical, ensure_ascii=True, separators=(",", ":")), strict=True
            )
            result = validated.model_dump(mode="json", exclude_none=False)
    except (ValidationError, TypeError, ValueError, OverflowError):
        raise ModelToolResultError("Tool result did not match its response schema.") from None

    _validate_model_semantics(model, result, require_model_identifier=True)
    _apply_model_field_sanitization(model, result)
    if marker_payload:
        result.update(marker_payload)

    if tool_name == "search_restaurants":
        if (
            len(result["items"]) > MAX_CATALOG_PAGE_REQUEST_LIMIT
            or result.get("limit", MAX_CATALOG_PAGE_REQUEST_LIMIT) > MAX_CATALOG_PAGE_REQUEST_LIMIT
        ):
            raise ModelToolResultError("Restaurant page exceeds the supported result limit.")
        for item in result["items"]:
            if not isinstance(item["id"], str) or not _RESTAURANT_ID_RE.fullmatch(item["id"]):
                raise ModelToolResultError("Invalid restaurant identifier.")
            _sanitize_partial_restaurant(item)
        result = _bounded_page_projection(result, maximum_items=MAX_SEARCH_RESTAURANTS_LIMIT)
    elif tool_name == "get_menu":
        if (
            len(result["items"]) > MAX_CATALOG_PAGE_REQUEST_LIMIT
            or result.get("limit", MAX_CATALOG_PAGE_REQUEST_LIMIT) > MAX_CATALOG_PAGE_REQUEST_LIMIT
        ):
            raise ModelToolResultError("Menu page exceeds the supported result limit.")
        for item in result["items"]:
            if (
                not isinstance(item["id"], str)
                or not _DISH_ID_RE.fullmatch(item["id"])
                or (
                    "restaurant_id" in item
                    and (
                        not isinstance(item["restaurant_id"], str)
                        or not _RESTAURANT_ID_RE.fullmatch(item["restaurant_id"])
                    )
                )
            ):
                raise ModelToolResultError("Invalid catalog identifier.")
            _sanitize_partial_dish(item)
        result = _bounded_page_projection(result, maximum_items=MAX_MENU_ITEMS_LIMIT)
    restaurant = result.get("restaurant")
    if isinstance(restaurant, dict):
        if not isinstance(restaurant["id"], str) or not _RESTAURANT_ID_RE.fullmatch(restaurant["id"]):
            raise ModelToolResultError("Invalid restaurant identifier.")
        _sanitize_restaurant(restaurant)
    _check_shape(result)
    encoded = json.dumps(
        result,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(encoded.encode("utf-8")) > MAX_MODEL_TOOL_RESULT_BYTES:
        raise ModelToolResultError("Tool result exceeded the model input size limit.")
    return result


def _legacy_partial_catalog(tool_name: str, payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Project documented partial historical catalog shapes without accepting unknown keys."""
    if tool_name == "search_restaurants":
        item_model, maximum = RestaurantRead, MAX_SEARCH_RESTAURANTS_LIMIT
    elif tool_name == "get_menu":
        item_model, maximum = DishRead, MAX_MENU_ITEMS_LIMIT
    else:
        return None
    return _validate_partial_envelope(payload, item_model=item_model, maximum_items=maximum)


def safe_model_tool_result(
    tool_name: str,
    payload: Mapping[str, Any],
    *,
    trusted_worker_error: bool = False,
) -> dict[str, Any]:
    """Return a normalized projection or fixed safe error, never raw fallback text."""
    if (
        trusted_worker_error
        and set(payload) == {"error", "message"}
        and isinstance(payload.get("error"), str)
        and isinstance(payload.get("message"), str)
    ):
        result = {
            "error": sanitize_catalog_string(payload["error"], 100),
            "message": sanitize_catalog_string(payload["message"], 1000),
        }
        encoded = json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        return result if len(encoded.encode("utf-8")) <= MAX_MODEL_TOOL_RESULT_BYTES else {
            "error": "invalid_tool_result",
            "message": "Tool result could not be safely represented.",
        }
    try:
        return normalize_model_tool_result(tool_name, payload)
    except ModelToolResultError:
        if tool_name not in _MODELS:
            return {"error": "invalid_tool_result", "message": "Tool result could not be safely represented."}
        legacy = _legacy_partial_catalog(tool_name, payload) if isinstance(payload, Mapping) else None
        if legacy is not None:
            return legacy
        # Keep established partial transactional projections only when they
        # contain the complete tool-specific transaction shape and no unknowns.
        if isinstance(payload, Mapping):
            partial = _partial_transaction_projection(tool_name, payload)
            if partial is not None:
                return partial
        return {
            "error": "invalid_tool_result",
            "message": "Tool result could not be safely represented.",
        }


def _partial_transaction_projection(tool_name: str, payload: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate legacy partial structured outputs without forwarding unknown fields."""
    if tool_name in {"add_to_cart", "view_cart"}:
        if not isinstance(payload.get("items"), list):
            return None
        try:
            result = _validate_partial_model_fields(payload, CartResponse)
            if len(result["items"]) > MAX_MODEL_TOOL_COLLECTION_LENGTH:
                return None
            for item in result["items"]:
                if not isinstance(item.get("dish_id"), str) or not _DISH_ID_RE.fullmatch(item["dish_id"]):
                    return None
            _check_shape(result)
            encoded = json.dumps(
                result,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
            return json.loads(encoded) if len(encoded.encode("utf-8")) <= MAX_MODEL_TOOL_RESULT_BYTES else None
        except (ModelToolResultError, KeyError, TypeError, ValueError, OverflowError):
            return None
    elif tool_name in {"preview_order", "place_order", "track_order", "cancel_order"}:
        # Partial order payloads are not safely projected: confirmation, status,
        # ownership-facing IDs and snapshots must validate against full schemas.
        return None
    else:
        return None
    try:
        _check_shape(result)
        encoded = json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    except (ModelToolResultError, TypeError, ValueError):
        return None
    return result if len(encoded.encode("utf-8")) <= MAX_MODEL_TOOL_RESULT_BYTES else None


def bound_tool_result_payload(tool_name: str, payload: Any) -> Any:
    """Compatibility name retained for existing callers and tests."""
    if not isinstance(payload, Mapping):
        return payload
    if tool_name == "add_to_cart":
        return safe_model_tool_result(tool_name, payload)
    if tool_name in {"search_restaurants", "get_menu"}:
        legacy = _legacy_partial_catalog(tool_name, payload)
        if legacy is not None:
            return legacy
    return safe_model_tool_result(tool_name, payload)