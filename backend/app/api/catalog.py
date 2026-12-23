from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Dish, Restaurant
from app.schemas.catalog import (
    DishRead,
    RestaurantListQuery,
    RestaurantListResponse,
    RestaurantMenuQuery,
    RestaurantMenuResponse,
    RestaurantRead,
)

router = APIRouter(prefix="/api/restaurants", tags=["restaurants"])


@router.get("", response_model=RestaurantListResponse)
def list_restaurants(
    filters: Annotated[RestaurantListQuery, Query()],
    db: Session = Depends(get_db),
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

    total = db.scalar(
        select(func.count()).select_from(Restaurant).where(*conditions)
    )
    restaurants = db.scalars(
        select(Restaurant)
        .where(*conditions)
        .order_by(Restaurant.name.asc(), Restaurant.id.asc())
        .offset(filters.offset)
        .limit(filters.limit)
    ).all()
    return RestaurantListResponse(
        items=[RestaurantRead.model_validate(restaurant) for restaurant in restaurants],
        total=total,
        limit=filters.limit,
        offset=filters.offset,
    )


@router.get("/{restaurant_id}", response_model=RestaurantRead)
def read_restaurant(
    restaurant_id: str,
    db: Session = Depends(get_db),
) -> RestaurantRead:
    restaurant = db.scalar(
        select(Restaurant).where(
            Restaurant.id == restaurant_id,
            Restaurant.is_active.is_(True),
        )
    )
    if restaurant is None:
        raise HTTPException(status_code=404, detail="Restaurant not found.")
    return RestaurantRead.model_validate(restaurant)


@router.get("/{restaurant_id}/menu", response_model=RestaurantMenuResponse)
def read_restaurant_menu(
    restaurant_id: str,
    filters: Annotated[RestaurantMenuQuery, Query()],
    db: Session = Depends(get_db),
) -> RestaurantMenuResponse:
    active_restaurant_id = db.scalar(
        select(Restaurant.id).where(
            Restaurant.id == restaurant_id,
            Restaurant.is_active.is_(True),
        )
    )
    if active_restaurant_id is None:
        raise HTTPException(status_code=404, detail="Restaurant not found.")

    conditions = [
        Dish.restaurant_id == active_restaurant_id,
        Dish.is_available.is_(filters.available),
    ]
    if filters.veg_type is not None:
        conditions.append(Dish.veg_type == filters.veg_type)
    if filters.jain_friendly is not None:
        conditions.append(Dish.jain_friendly.is_(filters.jain_friendly))
    if filters.exclude_allergens:
        conditions.append(~Dish.allergens.overlap(filters.exclude_allergens))
    if filters.max_price is not None:
        conditions.append(Dish.price <= filters.max_price)
    if filters.min_rating is not None:
        conditions.append(Dish.rating >= filters.min_rating)

    total = db.scalar(select(func.count()).select_from(Dish).where(*conditions))
    dishes = db.scalars(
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
        total=total,
        limit=filters.limit,
        offset=filters.offset,
    )
