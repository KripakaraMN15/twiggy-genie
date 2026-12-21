"""add catalog dataset fields

Revision ID: 3ea27f41f95b
Revises: b46ab412aec8
Create Date: 2026-12-21 21:01:23.425397

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = '3ea27f41f95b'
down_revision: Union[str, Sequence[str], None] = 'b46ab412aec8'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "restaurants",
        sa.Column("lat", sa.Numeric(precision=9, scale=6), nullable=False),
    )
    op.add_column(
        "restaurants",
        sa.Column("lng", sa.Numeric(precision=9, scale=6), nullable=False),
    )
    op.add_column(
        "restaurants",
        sa.Column("open_hours", sa.String(length=32), nullable=False),
    )
    op.add_column(
        "restaurants",
        sa.Column("is_open", sa.Boolean(), nullable=False),
    )
    op.add_column(
        "restaurants",
        sa.Column("price_band", sa.SmallInteger(), nullable=False),
    )
    op.create_check_constraint(
        "ck_restaurants_price_band_range",
        "restaurants",
        "price_band BETWEEN 1 AND 4",
    )

    op.add_column(
        "dishes",
        sa.Column("veg_type", sa.String(length=10), nullable=False),
    )
    op.add_column(
        "dishes",
        sa.Column("jain_friendly", sa.Boolean(), nullable=False),
    )
    op.add_column(
        "dishes",
        sa.Column("spice_level", sa.SmallInteger(), nullable=False),
    )
    op.add_column(
        "dishes",
        sa.Column(
            "allergens",
            postgresql.ARRAY(sa.String(length=100)),
            nullable=False,
        ),
    )
    op.add_column(
        "dishes",
        sa.Column("prep_minutes", sa.SmallInteger(), nullable=False),
    )
    op.add_column(
        "dishes",
        sa.Column("rating", sa.Numeric(precision=3, scale=2), nullable=False),
    )
    op.create_check_constraint(
        "ck_dishes_veg_type",
        "dishes",
        "veg_type IN ('veg', 'egg', 'nonveg')",
    )
    op.create_check_constraint(
        "ck_dishes_spice_level_range",
        "dishes",
        "spice_level BETWEEN 0 AND 5",
    )
    op.create_check_constraint(
        "ck_dishes_prep_minutes_nonnegative",
        "dishes",
        "prep_minutes >= 0",
    )
    op.create_check_constraint(
        "ck_dishes_rating_range",
        "dishes",
        "rating >= 0 AND rating <= 5",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint("ck_dishes_rating_range", "dishes", type_="check")
    op.drop_constraint("ck_dishes_prep_minutes_nonnegative", "dishes", type_="check")
    op.drop_constraint("ck_dishes_spice_level_range", "dishes", type_="check")
    op.drop_constraint("ck_dishes_veg_type", "dishes", type_="check")
    op.drop_column("dishes", "rating")
    op.drop_column("dishes", "prep_minutes")
    op.drop_column("dishes", "allergens")
    op.drop_column("dishes", "spice_level")
    op.drop_column("dishes", "jain_friendly")
    op.drop_column("dishes", "veg_type")

    op.drop_constraint(
        "ck_restaurants_price_band_range",
        "restaurants",
        type_="check",
    )
    op.drop_column("restaurants", "price_band")
    op.drop_column("restaurants", "is_open")
    op.drop_column("restaurants", "open_hours")
    op.drop_column("restaurants", "lng")
    op.drop_column("restaurants", "lat")
