"""add commerce integrity fields

Revision ID: 4a91d2c7e6b3
Revises: 8f1d9c121fe4
Create Date: 2026-12-23

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "4a91d2c7e6b3"
down_revision: Union[str, Sequence[str], None] = "8f1d9c121fe4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    has_mixed_restaurant_cart = bind.execute(
        sa.text(
            """
            SELECT EXISTS (
                SELECT 1
                FROM cart_items AS cart_item
                JOIN dishes AS dish ON dish.id = cart_item.dish_id
                GROUP BY cart_item.cart_id
                HAVING count(DISTINCT dish.restaurant_id) > 1
            )
            """
        )
    ).scalar_one()
    if has_mixed_restaurant_cart:
        raise RuntimeError(
            "Cannot enforce one restaurant per cart while mixed-restaurant carts exist; "
            "resolve those carts and retry the migration."
        )

    op.add_column("addresses", sa.Column("latitude", sa.Numeric(9, 6), nullable=True))
    op.add_column("addresses", sa.Column("longitude", sa.Numeric(9, 6), nullable=True))
    op.create_check_constraint(
        "ck_addresses_coordinate_pair_range",
        "addresses",
        "(latitude IS NULL AND longitude IS NULL) OR "
        "(latitude IS NOT NULL AND longitude IS NOT NULL "
        "AND latitude BETWEEN -90 AND 90 "
        "AND longitude BETWEEN -180 AND 180)",
    )

    op.add_column("orders", sa.Column("eta_minutes", sa.Integer(), nullable=True))
    op.add_column(
        "orders",
        sa.Column("accepted_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("preparing_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("out_for_delivery_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivered_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("cancelled_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_recipient_name", sa.String(length=200), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_phone", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_address_line_1", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_address_line_2", sa.String(length=255), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_city", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_state", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_postal_code", sa.String(length=20), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_country", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_instructions", sa.String(length=1000), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_latitude", sa.Numeric(9, 6), nullable=True),
    )
    op.add_column(
        "orders",
        sa.Column("delivery_longitude", sa.Numeric(9, 6), nullable=True),
    )
    op.create_check_constraint(
        "ck_orders_eta_minutes_nonnegative",
        "orders",
        "eta_minutes IS NULL OR eta_minutes >= 0",
    )
    op.create_check_constraint(
        "ck_orders_delivery_coordinate_pair_range",
        "orders",
        "(delivery_latitude IS NULL AND delivery_longitude IS NULL) OR "
        "(delivery_latitude IS NOT NULL AND delivery_longitude IS NOT NULL "
        "AND delivery_latitude BETWEEN -90 AND 90 "
        "AND delivery_longitude BETWEEN -180 AND 180)",
    )

    op.add_column("carts", sa.Column("restaurant_id", sa.String(length=4), nullable=True))
    op.create_foreign_key(
        "fk_carts_restaurant",
        "carts",
        "restaurants",
        ["restaurant_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.add_column(
        "cart_items",
        sa.Column("restaurant_id", sa.String(length=4), nullable=True),
    )
    op.execute(
        sa.text(
            """
            UPDATE cart_items AS cart_item
            SET restaurant_id = dish.restaurant_id
            FROM dishes AS dish
            WHERE dish.id = cart_item.dish_id
            """
        )
    )
    op.execute(
        sa.text(
            """
            UPDATE carts AS cart
            SET restaurant_id = cart_restaurant.restaurant_id
            FROM (
                SELECT cart_id, min(restaurant_id) AS restaurant_id
                FROM cart_items
                GROUP BY cart_id
            ) AS cart_restaurant
            WHERE cart.id = cart_restaurant.cart_id
            """
        )
    )
    op.alter_column("cart_items", "restaurant_id", nullable=False)

    op.create_unique_constraint(
        "uq_carts_id_restaurant",
        "carts",
        ["id", "restaurant_id"],
    )
    op.create_unique_constraint(
        "uq_dishes_id_restaurant",
        "dishes",
        ["id", "restaurant_id"],
    )
    op.drop_constraint("cart_items_cart_id_fkey", "cart_items", type_="foreignkey")
    op.drop_constraint("cart_items_dish_id_fkey", "cart_items", type_="foreignkey")
    op.create_foreign_key(
        "fk_cart_items_cart_restaurant",
        "cart_items",
        "carts",
        ["cart_id", "restaurant_id"],
        ["id", "restaurant_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_cart_items_dish_restaurant",
        "cart_items",
        "dishes",
        ["dish_id", "restaurant_id"],
        ["id", "restaurant_id"],
        ondelete="RESTRICT",
    )
    op.drop_index("ix_cart_items_dish_id", table_name="cart_items")
    op.create_index(
        "ix_cart_items_dish_restaurant",
        "cart_items",
        ["dish_id", "restaurant_id"],
        unique=False,
    )

    op.create_index(
        "ix_restaurants_open_city_cuisine_rating",
        "restaurants",
        ["city", "cuisine", "rating"],
        unique=False,
        postgresql_where=sa.text("is_active AND is_open"),
    )
    op.create_index(
        "ix_restaurants_open_cuisine",
        "restaurants",
        ["cuisine"],
        unique=False,
        postgresql_where=sa.text("is_active AND is_open"),
    )
    op.create_index(
        "ix_restaurants_open_rating",
        "restaurants",
        ["rating"],
        unique=False,
        postgresql_where=sa.text("is_active AND is_open"),
    )


def downgrade() -> None:
    op.drop_index("ix_restaurants_open_rating", table_name="restaurants")
    op.drop_index("ix_restaurants_open_cuisine", table_name="restaurants")
    op.drop_index("ix_restaurants_open_city_cuisine_rating", table_name="restaurants")

    op.drop_index("ix_cart_items_dish_restaurant", table_name="cart_items")
    op.create_index(
        "ix_cart_items_dish_id",
        "cart_items",
        ["dish_id"],
        unique=False,
    )
    op.drop_constraint(
        "fk_cart_items_dish_restaurant",
        "cart_items",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_cart_items_cart_restaurant",
        "cart_items",
        type_="foreignkey",
    )
    op.create_foreign_key(
        None,
        "cart_items",
        "dishes",
        ["dish_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_foreign_key(
        None,
        "cart_items",
        "carts",
        ["cart_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.drop_constraint("uq_dishes_id_restaurant", "dishes", type_="unique")
    op.drop_constraint("uq_carts_id_restaurant", "carts", type_="unique")
    op.drop_column("cart_items", "restaurant_id")
    op.drop_constraint("fk_carts_restaurant", "carts", type_="foreignkey")
    op.drop_column("carts", "restaurant_id")

    op.drop_constraint(
        "ck_orders_delivery_coordinate_pair_range",
        "orders",
        type_="check",
    )
    op.drop_constraint(
        "ck_orders_eta_minutes_nonnegative",
        "orders",
        type_="check",
    )
    for column in (
        "delivery_longitude",
        "delivery_latitude",
        "delivery_instructions",
        "delivery_country",
        "delivery_postal_code",
        "delivery_state",
        "delivery_city",
        "delivery_address_line_2",
        "delivery_address_line_1",
        "delivery_phone",
        "delivery_recipient_name",
        "cancelled_at",
        "delivered_at",
        "out_for_delivery_at",
        "preparing_at",
        "accepted_at",
        "eta_minutes",
    ):
        op.drop_column("orders", column)

    op.drop_constraint(
        "ck_addresses_coordinate_pair_range",
        "addresses",
        type_="check",
    )
    op.drop_column("addresses", "longitude")
    op.drop_column("addresses", "latitude")
