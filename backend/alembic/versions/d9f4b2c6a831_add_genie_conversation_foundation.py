"""add Genie conversation foundation

Revision ID: d9f4b2c6a831
Revises: c183a6f4d210
Create Date: 2026-12-24

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "d9f4b2c6a831"
down_revision: Union[str, Sequence[str], None] = "c183a6f4d210"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


conversation_status = sa.Enum("ACTIVE", "ARCHIVED", name="conversation_status")
conversation_message_role = sa.Enum("USER", "ASSISTANT", name="conversation_message_role")
conversation_turn_status = sa.Enum(
    "QUEUED", "RUNNING", "COMPLETED", "FAILED", "CANCELLED", name="conversation_turn_status"
)
conversation_event_type = sa.Enum(
    "TURN_QUEUED",
    "MESSAGE_DELTA",
    "TOOL_STARTED",
    "TOOL_RESULT",
    "CART_UPDATED",
    "CONFIRMATION_REQUIRED",
    "ERROR",
    "COMPLETED",
    name="conversation_event_type",
)
conversation_approval_status = sa.Enum(
    "PENDING",
    "FIRST_CONFIRMED",
    "HIGH_VALUE_CONFIRMED",
    "CONSUMED",
    "EXPIRED",
    "INVALIDATED",
    name="conversation_approval_status",
)


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("status", conversation_status, server_default="ACTIVE", nullable=False),
        sa.Column("next_event_sequence", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("next_event_sequence >= 1", name="ck_conversations_next_event_sequence_positive"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"], unique=False)
    op.create_index(
        "ix_conversations_user_status_updated_at",
        "conversations",
        ["user_id", "status", "updated_at", "id"],
        unique=False,
    )

    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("role", conversation_message_role, nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("provider_response_id", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_conversation_messages_conversation_id", "conversation_messages", ["conversation_id"], unique=False)
    op.create_index(
        "ix_conversation_messages_conversation_created_at",
        "conversation_messages",
        ["conversation_id", "created_at", "id"],
        unique=False,
    )

    op.create_table(
        "conversation_turns",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("user_message_id", sa.Uuid(), nullable=False),
        sa.Column("client_request_id", sa.Uuid(), nullable=False),
        sa.Column("status", conversation_turn_status, server_default="QUEUED", nullable=False),
        sa.Column("provider_response_id", sa.String(length=255), nullable=True),
        sa.Column("attempt_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("failure_code", sa.String(length=100), nullable=True),
        sa.Column("failure_detail", sa.String(length=1000), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("attempt_count >= 0", name="ck_conversation_turns_attempt_count_nonnegative"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_message_id"], ["conversation_messages.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "client_request_id", name="uq_conversation_turns_request"),
        sa.UniqueConstraint("user_message_id", name="uq_conversation_turns_user_message"),
    )
    op.create_index("ix_conversation_turns_conversation_id", "conversation_turns", ["conversation_id"], unique=False)
    op.create_index("ix_conversation_turns_status_created_at", "conversation_turns", ["status", "created_at"], unique=False)
    op.create_index(
        "uq_conversation_turns_active_conversation",
        "conversation_turns",
        ["conversation_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('QUEUED', 'RUNNING')"),
    )

    op.create_table(
        "conversation_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("turn_id", sa.Uuid(), nullable=True),
        sa.Column("message_id", sa.Uuid(), nullable=True),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column("event_type", conversation_event_type, nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("sequence_number >= 1", name="ck_conversation_events_sequence_positive"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["message_id"], ["conversation_messages.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["turn_id"], ["conversation_turns.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "sequence_number", name="uq_conversation_events_sequence"),
    )
    op.create_index("ix_conversation_events_conversation_id", "conversation_events", ["conversation_id"], unique=False)
    op.create_index(
        "ix_conversation_events_conversation_sequence",
        "conversation_events",
        ["conversation_id", "sequence_number"],
        unique=False,
    )

    op.create_table(
        "conversation_order_approvals",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("turn_id", sa.Uuid(), nullable=False),
        sa.Column("preview_event_id", sa.Uuid(), nullable=False),
        sa.Column("displayed_preview_hash", sa.String(length=64), nullable=False),
        sa.Column("m3_confirmation_token_hash", sa.String(length=64), nullable=False),
        sa.Column("m3_confirmation_expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("address_id", sa.Uuid(), nullable=False),
        sa.Column("total_amount", sa.Numeric(precision=12, scale=2), nullable=False),
        sa.Column("status", conversation_approval_status, server_default="PENDING", nullable=False),
        sa.Column("first_confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("high_value_confirmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("total_amount >= 0", name="ck_conversation_approvals_total_nonnegative"),
        sa.CheckConstraint("char_length(displayed_preview_hash) = 64", name="ck_conversation_approvals_preview_hash_length"),
        sa.CheckConstraint("char_length(m3_confirmation_token_hash) = 64", name="ck_conversation_approvals_token_hash_length"),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["preview_event_id"], ["conversation_events.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["turn_id"], ["conversation_turns.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_conversation_order_approvals_conversation_id", "conversation_order_approvals", ["conversation_id"], unique=False)
    op.create_index("ix_conversation_order_approvals_user_id", "conversation_order_approvals", ["user_id"], unique=False)
    op.create_index(
        "ix_conversation_approvals_user_status_expiry",
        "conversation_order_approvals",
        ["user_id", "status", "expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_conversation_approvals_user_status_expiry", table_name="conversation_order_approvals")
    op.drop_index("ix_conversation_order_approvals_user_id", table_name="conversation_order_approvals")
    op.drop_index("ix_conversation_order_approvals_conversation_id", table_name="conversation_order_approvals")
    op.drop_table("conversation_order_approvals")
    op.drop_index("ix_conversation_events_conversation_sequence", table_name="conversation_events")
    op.drop_index("ix_conversation_events_conversation_id", table_name="conversation_events")
    op.drop_table("conversation_events")
    op.drop_index("uq_conversation_turns_active_conversation", table_name="conversation_turns", postgresql_where=sa.text("status IN ('QUEUED', 'RUNNING')"))
    op.drop_index("ix_conversation_turns_status_created_at", table_name="conversation_turns")
    op.drop_index("ix_conversation_turns_conversation_id", table_name="conversation_turns")
    op.drop_table("conversation_turns")
    op.drop_index("ix_conversation_messages_conversation_created_at", table_name="conversation_messages")
    op.drop_index("ix_conversation_messages_conversation_id", table_name="conversation_messages")
    op.drop_table("conversation_messages")
    op.drop_index("ix_conversations_user_status_updated_at", table_name="conversations")
    op.drop_index("ix_conversations_user_id", table_name="conversations")
    op.drop_table("conversations")

    bind = op.get_bind()
    for enum_type in (
        conversation_approval_status,
        conversation_event_type,
        conversation_turn_status,
        conversation_message_role,
        conversation_status,
    ):
        enum_type.drop(bind, checkfirst=False)
