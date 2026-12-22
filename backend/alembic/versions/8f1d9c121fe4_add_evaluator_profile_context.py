"""add evaluator profile context

Revision ID: 8f1d9c121fe4
Revises: 3ea27f41f95b
Create Date: 2026-12-22 10:27:25.843253

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8f1d9c121fe4'
down_revision: Union[str, Sequence[str], None] = '3ea27f41f95b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "user_profiles",
        sa.Column("city", sa.String(length=100), nullable=True),
    )
    op.add_column(
        "user_profiles",
        sa.Column("budget", sa.Numeric(precision=12, scale=2), nullable=True),
    )
    op.create_check_constraint(
        "ck_user_profiles_budget_positive",
        "user_profiles",
        "budget IS NULL OR budget > 0",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        "ck_user_profiles_budget_positive",
        "user_profiles",
        type_="check",
    )
    op.drop_column("user_profiles", "budget")
    op.drop_column("user_profiles", "city")
