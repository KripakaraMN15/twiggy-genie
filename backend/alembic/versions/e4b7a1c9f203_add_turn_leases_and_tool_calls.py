"""add turn leases and durable tool calls

Revision ID: e4b7a1c9f203
Revises: d9f4b2c6a831
Create Date: 2026-12-24

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "e4b7a1c9f203"
down_revision: Union[str, Sequence[str], None] = "d9f4b2c6a831"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


tool_side_effect_class = postgresql.ENUM(
    "READ_ONLY",
    "MUTATING",
    "IRREVERSIBLE",
    name="tool_side_effect_class",
    create_type=False,
)
tool_call_status = postgresql.ENUM(
    "STARTED",
    "SUCCEEDED",
    "FAILED",
    "UNKNOWN_OUTCOME",
    name="tool_call_status",
    create_type=False,
)


def upgrade() -> None:
    bind = op.get_bind()
    tool_side_effect_class.create(bind, checkfirst=False)
    tool_call_status.create(bind, checkfirst=False)

    op.add_column("conversation_turns", sa.Column("worker_id", sa.String(length=128), nullable=True))
    op.add_column("conversation_turns", sa.Column("lease_token", sa.Uuid(), nullable=True))
    op.add_column("conversation_turns", sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("conversation_turns", sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("conversation_turns", sa.Column("cancel_requested_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("conversation_turns", sa.Column("assistant_message_id", sa.Uuid(), nullable=True))

    op.create_foreign_key(
        "fk_conversation_turns_assistant_message_id",
        "conversation_turns",
        "conversation_messages",
        ["assistant_message_id"],
        ["id"],
        ondelete="SET NULL",
    )
    op.create_unique_constraint(
        "uq_conversation_turns_assistant_message",
        "conversation_turns",
        ["assistant_message_id"],
    )
    op.create_check_constraint(
        "ck_conversation_turns_distinct_messages",
        "conversation_turns",
        "assistant_message_id IS NULL OR assistant_message_id <> user_message_id",
    )
    op.create_index(
        "ix_conversation_turns_running_lease_expires",
        "conversation_turns",
        ["lease_expires_at"],
        unique=False,
        postgresql_where=sa.text("status = 'RUNNING'"),
    )

    op.create_table(
        "conversation_tool_calls",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("turn_id", sa.Uuid(), nullable=False),
        sa.Column("step_key", sa.String(length=128), nullable=False),
        sa.Column("tool_name", sa.String(length=100), nullable=False),
        sa.Column("side_effect_class", tool_side_effect_class, nullable=False),
        sa.Column("arguments_hash", sa.String(length=64), nullable=False),
        sa.Column("status", tool_call_status, nullable=False),
        sa.Column("attempt_count", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("result_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("error_code", sa.String(length=100), nullable=True),
        sa.Column("dispatched_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("attempt_count >= 1", name="ck_conversation_tool_calls_attempt_count_positive"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["turn_id"], ["conversation_turns.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("turn_id", "step_key", name="uq_conversation_tool_calls_turn_step"),
    )
    op.create_index(
        "ix_conversation_tool_calls_conversation_id",
        "conversation_tool_calls",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        "ix_conversation_tool_calls_turn_id",
        "conversation_tool_calls",
        ["turn_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_conversation_tool_calls_turn_id", table_name="conversation_tool_calls")
    op.drop_index("ix_conversation_tool_calls_conversation_id", table_name="conversation_tool_calls")
    op.drop_table("conversation_tool_calls")

    op.drop_index(
        "ix_conversation_turns_running_lease_expires",
        table_name="conversation_turns",
        postgresql_where=sa.text("status = 'RUNNING'"),
    )
    op.drop_constraint("ck_conversation_turns_distinct_messages", "conversation_turns", type_="check")
    op.drop_constraint("uq_conversation_turns_assistant_message", "conversation_turns", type_="unique")
    op.drop_constraint("fk_conversation_turns_assistant_message_id", "conversation_turns", type_="foreignkey")
    op.drop_column("conversation_turns", "assistant_message_id")
    op.drop_column("conversation_turns", "cancel_requested_at")
    op.drop_column("conversation_turns", "heartbeat_at")
    op.drop_column("conversation_turns", "lease_expires_at")
    op.drop_column("conversation_turns", "lease_token")
    op.drop_column("conversation_turns", "worker_id")

    bind = op.get_bind()
    tool_call_status.drop(bind, checkfirst=False)
    tool_side_effect_class.drop(bind, checkfirst=False)
