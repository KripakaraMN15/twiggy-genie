"""bind order confirmations to preview state

Revision ID: a7c2f95d134b
Revises: 4a91d2c7e6b3
Create Date: 2026-12-23

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a7c2f95d134b"
down_revision: Union[str, Sequence[str], None] = "4a91d2c7e6b3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "order_confirmations",
        sa.Column("address_id", sa.Uuid(), nullable=True),
    )
    op.add_column(
        "order_confirmations",
        sa.Column("preview_fingerprint", sa.String(length=64), nullable=True),
    )
    op.create_foreign_key(
        "fk_order_confirmations_address_owner",
        "order_confirmations",
        "addresses",
        ["address_id", "user_id"],
        ["id", "user_id"],
        ondelete="CASCADE",
    )
    op.create_index(
        "ix_order_confirmations_address_id",
        "order_confirmations",
        ["address_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_order_confirmations_address_id",
        table_name="order_confirmations",
    )
    op.drop_constraint(
        "fk_order_confirmations_address_owner",
        "order_confirmations",
        type_="foreignkey",
    )
    op.drop_column("order_confirmations", "preview_fingerprint")
    op.drop_column("order_confirmations", "address_id")
