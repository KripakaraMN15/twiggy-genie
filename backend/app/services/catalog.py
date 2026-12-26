from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Dish, Restaurant
from app.schemas.catalog import (
    DishRead,
    RestaurantListQuery,
    RestaurantListResponse,
    RestaurantMenuQuery,
    RestaurantMenuResponse,
    RestaurantRead,
)
from app.services.guardrails import normalize_allergen


class CatalogRestaurantNotFoundError(LookupError):
    pass


def search_restaurants(
    session: Session,
    filters: RestaurantListQuery,
) -> RestaurantListResponse:
    conditions = [Restaurant.is_active.is_(True)]
    if filters.city is not None:
        conditions.append(Restaurant.city == filters.city)
    if filters.cuisine is not None:
        conditions.append(Restaurant.cuisine == filters.cuisine)
    if filters.min_rating is not None:
        conditions.append(Restaurant.rating >= filters.min_rating)
    if filters.price_band is not None:
        conditions.append(Restaurant.price_band == filters.price_band)
    if filters.available is not None:
        conditions.append(Restaurant.is_open.is_(filters.available))

    total = session.scalar(
        select(func.count()).select_from(Restaurant).where(*conditions)
    )
    restaurants = session.scalars(
        select(Restaurant)
        .where(*conditions)
        .order_by(Restaurant.name.asc(), Restaurant.id.asc())
        .offset(filters.offset)
        .limit(filters.limit)
    ).all()
    return RestaurantListResponse(
        items=[
            RestaurantRead.model_validate(restaurant)
            for restaurant in restaurants
        ],
        total=total or 0,
        limit=filters.limit,
        offset=filters.offset,
    )


def get_restaurant_menu(
    session: Session,
    restaurant_id: str,
    filters: RestaurantMenuQuery,
) -> RestaurantMenuResponse:
    active_restaurant_id = session.scalar(
        select(Restaurant.id).where(
            Restaurant.id == restaurant_id,
            Restaurant.is_active.is_(True),
        )
    )
    if active_restaurant_id is None:
        raise CatalogRestaurantNotFoundError("Restaurant not found.")

    conditions = [
        Dish.restaurant_id == active_restaurant_id,
        Dish.is_available.is_(filters.available),
    ]
    if filters.veg_type is not None:
        conditions.append(Dish.veg_type == filters.veg_type)
    if filters.jain_friendly is not None:
        conditions.append(Dish.jain_friendly.is_(filters.jain_friendly))
    if filters.exclude_allergens:
        # Advisory convenience filter only: the cart and order services
        # independently enforce the user's stored allergen restrictions, so
        # omitting or spoofing this model-supplied argument never weakens
        # safety. Normalizing lets callers use aliases such as "Peanuts".
        excluded = sorted(
            {normalize_allergen(value) for value in filters.exclude_allergens}
        )
        conditions.append(~Dish.allergens.overlap(excluded))
    if filters.max_price is not None:
        conditions.append(Dish.price <= filters.max_price)
    if filters.min_rating is not None:
        conditions.append(Dish.rating >= filters.min_rating)

    total = session.scalar(select(func.count()).select_from(Dish).where(*conditions))
    dishes = session.scalars(
        select(Dish)
        .where(*conditions)
        .order_by(
            Dish.category.asc().nulls_first(),
            Dish.name.asc(),
            Dish.id.asc(),
        )
        .offset(filters.offset)
        .limit(filters.limit)
    ).all()
    return RestaurantMenuResponse(
        items=[DishRead.model_validate(dish) for dish in dishes],
        total=total or 0,
        limit=filters.limit,
        offset=filters.offset,
    )
