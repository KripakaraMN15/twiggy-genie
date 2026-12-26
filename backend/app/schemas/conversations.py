from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.enums import (
    ConversationApprovalStatus,
    ConversationEventType,
    ConversationMessageRole,
    ConversationStatus,
    ConversationTurnStatus,
)

_Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
_MessageContent = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000),
]
_ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class CreateConversationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: _Title = "New conversation"


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    status: ConversationStatus
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationRead]
    total: int
    limit: int
    offset: int


class SendConversationMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: _MessageContent
    client_request_id: UUID


class ConversationMessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    role: ConversationMessageRole
    content: str
    created_at: datetime


class ConversationMessagesResponse(BaseModel):
    items: list[ConversationMessageRead]
    total: int
    limit: int
    offset: int


class ConversationDetailResponse(ConversationRead):
    messages: ConversationMessagesResponse


class ConversationTurnRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_message_id: UUID
    status: ConversationTurnStatus
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class MessageAcceptedResponse(BaseModel):
    message: ConversationMessageRead
    turn: ConversationTurnRead
    duplicate: bool


class TurnQueuedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["turn_queued"] = "turn_queued"
    turn_id: UUID


class MessageDeltaPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["message_delta"] = "message_delta"
    delta: Annotated[str, StringConstraints(max_length=4096)]


class ToolStartedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_started"] = "tool_started"
    tool_call_id: UUID
    tool_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class ToolResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["tool_result"] = "tool_result"
    tool_call_id: UUID
    tool_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    success: bool
    summary: _ShortText


class CartUpdatedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["cart_updated"] = "cart_updated"
    cart_id: UUID | None
    item_count: Annotated[int, Field(ge=0)]
    subtotal: Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]


class ConfirmationRequiredPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["confirmation_required"] = "confirmation_required"
    approval_id: UUID
    total_amount: Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]
    expires_at: datetime
    requires_high_value_confirmation: bool


class ApprovalConfirmedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["approval_confirmed"] = "approval_confirmed"
    approval_id: UUID
    status: ConversationApprovalStatus
    total_amount: Annotated[Decimal, Field(ge=0, max_digits=12, decimal_places=2)]
    confirmed_at: datetime
    expires_at: datetime


class ErrorPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["error"] = "error"
    code: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    message: _ShortText
    retryable: bool


class CompletedPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["completed"] = "completed"
    status: Literal["completed"] = "completed"


ConversationEventPayload = Annotated[
    Union[
        TurnQueuedPayload,
        MessageDeltaPayload,
        ToolStartedPayload,
        ToolResultPayload,
        CartUpdatedPayload,
        ConfirmationRequiredPayload,
        ApprovalConfirmedPayload,
        ErrorPayload,
        CompletedPayload,
    ],
    Field(discriminator="kind"),
]


class ConversationEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    sequence_number: int = Field(ge=1)
    turn_id: UUID | None
    message_id: UUID | None
    event_type: ConversationEventType
    payload: ConversationEventPayload
    created_at: datetime


class ConversationEventsResponse(BaseModel):
    items: list[ConversationEventRead]
    limit: int
    after_sequence: int = Field(ge=0)
    next_after_sequence: int | None = Field(default=None, ge=0)
    has_more: bool


class ConversationApprovalRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    status: ConversationApprovalStatus
    address_id: UUID
    total_amount: Decimal
    m3_confirmation_expires_at: datetime
    expires_at: datetime
    first_confirmed_at: datetime | None
    high_value_confirmed_at: datetime | None
