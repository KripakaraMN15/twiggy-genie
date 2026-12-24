from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum as SQLAlchemyEnum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.common import TimestampMixin, utc_now
from app.models.enums import (
    ConversationApprovalStatus,
    ConversationEventType,
    ConversationMessageRole,
    ConversationStatus,
    ConversationTurnStatus,
    ToolCallStatus,
    ToolSideEffectClass,
)


def _enum_column(enum_type: type, name: str):
    return SQLAlchemyEnum(
        enum_type,
        name=name,
        values_callable=lambda members: [member.value for member in members],
    )


class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (
        CheckConstraint(
            "next_event_sequence >= 1",
            name="ck_conversations_next_event_sequence_positive",
        ),
        Index(
            "ix_conversations_user_status_updated_at",
            "user_id",
            "status",
            "updated_at",
            "id",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[ConversationStatus] = mapped_column(
        _enum_column(ConversationStatus, "conversation_status"),
        default=ConversationStatus.ACTIVE,
        server_default=ConversationStatus.ACTIVE.value,
        nullable=False,
    )
    next_event_sequence: Mapped[int] = mapped_column(
        Integer,
        default=1,
        server_default=text("1"),
        nullable=False,
    )

    user: Mapped["User"] = relationship(back_populates="conversations")
    messages: Mapped[list["ConversationMessage"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    turns: Mapped[list["ConversationTurn"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    events: Mapped[list["ConversationEvent"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    approvals: Mapped[list["ConversationOrderApproval"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )
    tool_calls: Mapped[list["ConversationToolCall"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
    )


class ConversationMessage(Base):
    __tablename__ = "conversation_messages"
    __table_args__ = (
        Index(
            "ix_conversation_messages_conversation_created_at",
            "conversation_id",
            "created_at",
            "id",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[ConversationMessageRole] = mapped_column(
        _enum_column(ConversationMessageRole, "conversation_message_role"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    provider_response_id: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        server_default=func.now(),
        nullable=False,
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    turn: Mapped["ConversationTurn | None"] = relationship(
        back_populates="user_message",
        foreign_keys="ConversationTurn.user_message_id",
        uselist=False,
    )
    assistant_turn: Mapped["ConversationTurn | None"] = relationship(
        back_populates="assistant_message",
        foreign_keys="ConversationTurn.assistant_message_id",
        uselist=False,
    )
    events: Mapped[list["ConversationEvent"]] = relationship(back_populates="message")


class ConversationTurn(TimestampMixin, Base):
    __tablename__ = "conversation_turns"
    __table_args__ = (
        UniqueConstraint("conversation_id", "client_request_id", name="uq_conversation_turns_request"),
        UniqueConstraint("user_message_id", name="uq_conversation_turns_user_message"),
        UniqueConstraint("assistant_message_id", name="uq_conversation_turns_assistant_message"),
        CheckConstraint("attempt_count >= 0", name="ck_conversation_turns_attempt_count_nonnegative"),
        CheckConstraint(
            "assistant_message_id IS NULL OR assistant_message_id <> user_message_id",
            name="ck_conversation_turns_distinct_messages",
        ),
        Index("ix_conversation_turns_status_created_at", "status", "created_at"),
        Index(
            "uq_conversation_turns_active_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=text("status IN ('QUEUED', 'RUNNING')"),
        ),
        Index(
            "ix_conversation_turns_running_lease_expires",
            "lease_expires_at",
            postgresql_where=text("status = 'RUNNING'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_message_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_messages.id", ondelete="CASCADE"),
        nullable=False,
    )
    assistant_message_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey(
            "conversation_messages.id",
            name="fk_conversation_turns_assistant_message_id",
            ondelete="SET NULL",
        ),
    )
    client_request_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    status: Mapped[ConversationTurnStatus] = mapped_column(
        _enum_column(ConversationTurnStatus, "conversation_turn_status"),
        default=ConversationTurnStatus.QUEUED,
        server_default=ConversationTurnStatus.QUEUED.value,
        nullable=False,
    )
    provider_response_id: Mapped[str | None] = mapped_column(String(255))
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )
    worker_id: Mapped[str | None] = mapped_column(String(128))
    lease_token: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    failure_code: Mapped[str | None] = mapped_column(String(100))
    failure_detail: Mapped[str | None] = mapped_column(String(1000))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    conversation: Mapped[Conversation] = relationship(back_populates="turns")
    user_message: Mapped[ConversationMessage] = relationship(
        back_populates="turn",
        foreign_keys=[user_message_id],
    )
    assistant_message: Mapped[ConversationMessage | None] = relationship(
        back_populates="assistant_turn",
        foreign_keys=[assistant_message_id],
    )
    events: Mapped[list["ConversationEvent"]] = relationship(back_populates="turn")
    approvals: Mapped[list["ConversationOrderApproval"]] = relationship(back_populates="turn")
    tool_calls: Mapped[list["ConversationToolCall"]] = relationship(
        back_populates="turn",
        cascade="all, delete-orphan",
    )


class ConversationToolCall(Base):
    __tablename__ = "conversation_tool_calls"
    __table_args__ = (
        UniqueConstraint("turn_id", "step_key", name="uq_conversation_tool_calls_turn_step"),
        CheckConstraint("attempt_count >= 1", name="ck_conversation_tool_calls_attempt_count_positive"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_turns.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    step_key: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    side_effect_class: Mapped[ToolSideEffectClass] = mapped_column(
        _enum_column(ToolSideEffectClass, "tool_side_effect_class"),
        nullable=False,
    )
    arguments_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[ToolCallStatus] = mapped_column(
        _enum_column(ToolCallStatus, "tool_call_status"),
        nullable=False,
    )
    attempt_count: Mapped[int] = mapped_column(
        Integer,
        default=1,
        server_default=text("1"),
        nullable=False,
    )
    result_payload: Mapped[dict | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(100))
    dispatched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        server_default=func.now(),
        nullable=False,
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    conversation: Mapped[Conversation] = relationship(back_populates="tool_calls")
    turn: Mapped[ConversationTurn] = relationship(back_populates="tool_calls")


class ConversationEvent(Base):
    __tablename__ = "conversation_events"
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_number", name="uq_conversation_events_sequence"),
        CheckConstraint("sequence_number >= 1", name="ck_conversation_events_sequence_positive"),
        Index("ix_conversation_events_conversation_sequence", "conversation_id", "sequence_number"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_turns.id", ondelete="SET NULL"),
    )
    message_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_messages.id", ondelete="SET NULL"),
    )
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False)
    event_type: Mapped[ConversationEventType] = mapped_column(
        _enum_column(ConversationEventType, "conversation_event_type"),
        nullable=False,
    )
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        server_default=func.now(),
        nullable=False,
    )

    conversation: Mapped[Conversation] = relationship(back_populates="events")
    turn: Mapped[ConversationTurn | None] = relationship(back_populates="events")
    message: Mapped[ConversationMessage | None] = relationship(back_populates="events")
    preview_approvals: Mapped[list["ConversationOrderApproval"]] = relationship(
        back_populates="preview_event"
    )


class ConversationOrderApproval(TimestampMixin, Base):
    __tablename__ = "conversation_order_approvals"
    __table_args__ = (
        CheckConstraint("total_amount >= 0", name="ck_conversation_approvals_total_nonnegative"),
        CheckConstraint(
            "char_length(displayed_preview_hash) = 64",
            name="ck_conversation_approvals_preview_hash_length",
        ),
        CheckConstraint(
            "char_length(m3_confirmation_token_hash) = 64",
            name="ck_conversation_approvals_token_hash_length",
        ),
        Index("ix_conversation_approvals_user_status_expiry", "user_id", "status", "expires_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    conversation_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_turns.id", ondelete="CASCADE"),
        nullable=False,
    )
    preview_event_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("conversation_events.id", ondelete="RESTRICT"),
        nullable=False,
    )
    displayed_preview_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    m3_confirmation_token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    m3_confirmation_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    address_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    total_amount: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    status: Mapped[ConversationApprovalStatus] = mapped_column(
        _enum_column(ConversationApprovalStatus, "conversation_approval_status"),
        default=ConversationApprovalStatus.PENDING,
        server_default=ConversationApprovalStatus.PENDING.value,
        nullable=False,
    )
    first_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    high_value_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    conversation: Mapped[Conversation] = relationship(back_populates="approvals")
    user: Mapped["User"] = relationship(back_populates="conversation_order_approvals")
    turn: Mapped[ConversationTurn] = relationship(back_populates="approvals")
    preview_event: Mapped[ConversationEvent] = relationship(back_populates="preview_approvals")
