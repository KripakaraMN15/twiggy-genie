"""snapshot restaurant details on orders

Revision ID: c183a6f4d210
Revises: a7c2f95d134b
Create Date: 2026-12-23

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c183a6f4d210"
down_revision: Union[str, Sequence[str], None] = "a7c2f95d134b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("orders", sa.Column("restaurant_name", sa.String(length=200)))
    op.add_column("orders", sa.Column("restaurant_description", sa.Text()))
    op.add_column("orders", sa.Column("restaurant_cuisine", sa.String(length=100)))
    op.add_column("orders", sa.Column("restaurant_address", sa.String(length=255)))
    op.add_column("orders", sa.Column("restaurant_city", sa.String(length=100)))
    op.add_column("orders", sa.Column("restaurant_latitude", sa.Numeric(9, 6)))
    op.add_column("orders", sa.Column("restaurant_longitude", sa.Numeric(9, 6)))
    op.add_column("orders", sa.Column("restaurant_rating", sa.Numeric(3, 2)))
    op.add_column("orders", sa.Column("restaurant_open_hours", sa.String(length=32)))
    op.add_column("orders", sa.Column("restaurant_is_open", sa.Boolean()))
    op.add_column("orders", sa.Column("restaurant_price_band", sa.SmallInteger()))
    op.execute(
        sa.text(
            "UPDATE orders AS order_record SET "
            "restaurant_name = restaurant.name, "
            "restaurant_description = restaurant.description, "
            "restaurant_cuisine = restaurant.cuisine, "
            "restaurant_address = restaurant.address, "
            "restaurant_city = restaurant.city, "
            "restaurant_latitude = restaurant.lat, "
            "restaurant_longitude = restaurant.lng, "
            "restaurant_rating = restaurant.rating, "
            "restaurant_open_hours = restaurant.open_hours, "
            "restaurant_is_open = restaurant.is_open, "
            "restaurant_price_band = restaurant.price_band "
            "FROM restaurants AS restaurant "
            "WHERE order_record.restaurant_id = restaurant.id"
        )
    )
    required_snapshot_columns = {
        "restaurant_name": sa.String(length=200),
        "restaurant_latitude": sa.Numeric(9, 6),
        "restaurant_longitude": sa.Numeric(9, 6),
        "restaurant_open_hours": sa.String(length=32),
        "restaurant_is_open": sa.Boolean(),
        "restaurant_price_band": sa.SmallInteger(),
    }
    for column_name, column_type in required_snapshot_columns.items():
        op.alter_column(
            "orders",
            column_name,
            existing_type=column_type,
            nullable=False,
        )
    op.create_check_constraint(
        "ck_orders_restaurant_price_band_range",
        "orders",
        "restaurant_price_band BETWEEN 1 AND 4",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_orders_restaurant_price_band_range",
        "orders",
        type_="check",
    )
    op.drop_column("orders", "restaurant_price_band")
    op.drop_column("orders", "restaurant_is_open")
    op.drop_column("orders", "restaurant_open_hours")
    op.drop_column("orders", "restaurant_rating")
    op.drop_column("orders", "restaurant_longitude")
    op.drop_column("orders", "restaurant_latitude")
    op.drop_column("orders", "restaurant_city")
    op.drop_column("orders", "restaurant_address")
    op.drop_column("orders", "restaurant_cuisine")
    op.drop_column("orders", "restaurant_description")
    op.drop_column("orders", "restaurant_name")
