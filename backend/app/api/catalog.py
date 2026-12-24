from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Restaurant
from app.schemas.catalog import (
    RestaurantListQuery,
    RestaurantListResponse,
    RestaurantMenuQuery,
    RestaurantMenuResponse,
    RestaurantRead,
)
from app.services.catalog import (
    CatalogRestaurantNotFoundError,
    get_restaurant_menu,
    search_restaurants,
)

router = APIRouter(prefix="/api/restaurants", tags=["restaurants"])


@router.get("", response_model=RestaurantListResponse)
def list_restaurants(
    filters: Annotated[RestaurantListQuery, Query()],
    db: Session = Depends(get_db),
) -> RestaurantListResponse:
    return search_restaurants(db, filters)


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
    try:
        return get_restaurant_menu(db, restaurant_id, filters)
    except CatalogRestaurantNotFoundError:
        raise HTTPException(status_code=404, detail="Restaurant not found.")
