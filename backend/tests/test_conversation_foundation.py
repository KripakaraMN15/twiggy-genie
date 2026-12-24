import importlib.util
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import DateTime, Integer, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB

from app import models
from app.models import (
    Conversation,
    ConversationEvent,
    ConversationToolCall,
    ConversationTurn,
    ToolCallStatus,
    ToolSideEffectClass,
)
from app.schemas.conversations import (
    ConfirmationRequiredPayload,
    CreateConversationRequest,
    SendConversationMessageRequest,
    TurnQueuedPayload,
)


def _migration_module(filename: str, module_name: str):
    path = Path(__file__).resolve().parents[1] / "alembic" / "versions" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conversation_migration_has_expected_parent():
    migration = _migration_module(
        "d9f4b2c6a831_add_genie_conversation_foundation.py",
        "genie_conversation_migration",
    )

    assert migration.revision == "d9f4b2c6a831"
    assert migration.down_revision == "c183a6f4d210"


def test_turn_lease_and_tool_call_migration_parent_and_structure():
    migration = _migration_module(
        "e4b7a1c9f203_add_turn_leases_and_tool_calls.py",
        "genie_turn_leases_and_tool_calls_migration",
    )

    assert migration.revision == "e4b7a1c9f203"
    assert migration.down_revision == "d9f4b2c6a831"

    source = Path(migration.__file__).read_text(encoding="utf-8")
    upgrade_body = source.split("def downgrade()", 1)[0]
    downgrade_body = source.split("def downgrade()", 1)[1]

    # Upgrade creates enums before table, adds columns before constraints/indexes.
    assert upgrade_body.index("tool_side_effect_class.create(") < upgrade_body.index(
        '"conversation_tool_calls"'
    )
    assert upgrade_body.index("tool_call_status.create(") < upgrade_body.index(
        '"conversation_tool_calls"'
    )
    assert upgrade_body.index('"assistant_message_id"') < upgrade_body.index(
        "fk_conversation_turns_assistant_message_id"
    )
    assert upgrade_body.index('"lease_expires_at"') < upgrade_body.index(
        "ix_conversation_turns_running_lease_expires"
    )

    # Downgrade drops dependent table before enums and constraints before columns.
    assert downgrade_body.index('op.drop_table("conversation_tool_calls")') < downgrade_body.index(
        "tool_call_status.drop("
    )
    assert downgrade_body.index("ck_conversation_turns_distinct_messages") < downgrade_body.index(
        'op.drop_column("conversation_turns", "assistant_message_id")'
    )
    assert downgrade_body.index("uq_conversation_turns_assistant_message") < downgrade_body.index(
        'op.drop_column("conversation_turns", "assistant_message_id")'
    )
    assert downgrade_body.index("fk_conversation_turns_assistant_message_id") < downgrade_body.index(
        'op.drop_column("conversation_turns", "assistant_message_id")'
    )
    assert downgrade_body.index("ix_conversation_turns_running_lease_expires") < downgrade_body.index(
        'op.drop_column("conversation_turns", "lease_expires_at")'
    )


def test_conversation_models_define_sequence_and_turn_integrity_constraints():
    conversation_constraints = {constraint.name for constraint in Conversation.__table__.constraints}
    event_constraints = {constraint.name for constraint in ConversationEvent.__table__.constraints}
    turn_constraints = {constraint.name for constraint in ConversationTurn.__table__.constraints}
    turn_indexes = {index.name for index in ConversationTurn.__table__.indexes}

    assert "ck_conversations_next_event_sequence_positive" in conversation_constraints
    assert "uq_conversation_events_sequence" in event_constraints
    assert "uq_conversation_turns_request" in turn_constraints
    assert "uq_conversation_turns_user_message" in turn_constraints
    assert "uq_conversation_turns_active_conversation" in turn_indexes
    assert "uq_conversation_turns_assistant_message" in turn_constraints
    assert "ck_conversation_turns_distinct_messages" in turn_constraints
    assert "ix_conversation_turns_running_lease_expires" in turn_indexes


def test_turn_lease_and_tool_call_models_enums_and_exports():
    assert "ConversationToolCall" in models.__all__
    assert "ToolCallStatus" in models.__all__
    assert "ToolSideEffectClass" in models.__all__

    assert [m.value for m in ToolSideEffectClass] == ["READ_ONLY", "MUTATING", "IRREVERSIBLE"]
    assert [m.value for m in ToolCallStatus] == [
        "STARTED",
        "SUCCEEDED",
        "FAILED",
        "UNKNOWN_OUTCOME",
    ]

    turn_cols = ConversationTurn.__table__.columns
    assert isinstance(turn_cols["worker_id"].type, String)
    assert turn_cols["worker_id"].type.length == 128
    assert turn_cols["worker_id"].nullable is True
    assert isinstance(turn_cols["lease_token"].type, Uuid)
    assert turn_cols["lease_token"].nullable is True
    for ts_col in ("lease_expires_at", "heartbeat_at", "cancel_requested_at"):
        assert isinstance(turn_cols[ts_col].type, DateTime)
        assert turn_cols[ts_col].type.timezone is True
        assert turn_cols[ts_col].nullable is True
    assert isinstance(turn_cols["assistant_message_id"].type, Uuid)
    assert turn_cols["assistant_message_id"].nullable is True
    assistant_fks = list(turn_cols["assistant_message_id"].foreign_keys)
    assert len(assistant_fks) == 1
    assert assistant_fks[0].target_fullname == "conversation_messages.id"
    assert assistant_fks[0].ondelete == "SET NULL"

    tool_cols = ConversationToolCall.__table__.columns
    assert isinstance(tool_cols["id"].type, Uuid)
    assert isinstance(tool_cols["conversation_id"].type, Uuid)
    assert isinstance(tool_cols["turn_id"].type, Uuid)
    assert isinstance(tool_cols["step_key"].type, String)
    assert tool_cols["step_key"].type.length == 128
    assert tool_cols["step_key"].nullable is False
    assert isinstance(tool_cols["tool_name"].type, String)
    assert tool_cols["tool_name"].type.length == 100
    assert tool_cols["tool_name"].nullable is False
    assert isinstance(tool_cols["arguments_hash"].type, String)
    assert tool_cols["arguments_hash"].type.length == 64
    assert tool_cols["arguments_hash"].nullable is False
    assert isinstance(tool_cols["attempt_count"].type, Integer)
    assert tool_cols["attempt_count"].nullable is False
    assert isinstance(tool_cols["result_payload"].type, JSONB)
    assert tool_cols["result_payload"].nullable is True
    assert isinstance(tool_cols["error_code"].type, String)
    assert tool_cols["error_code"].type.length == 100
    assert tool_cols["error_code"].nullable is True
    assert isinstance(tool_cols["dispatched_at"].type, DateTime)
    assert tool_cols["dispatched_at"].type.timezone is True
    assert tool_cols["dispatched_at"].nullable is False
    assert isinstance(tool_cols["completed_at"].type, DateTime)
    assert tool_cols["completed_at"].type.timezone is True
    assert tool_cols["completed_at"].nullable is True

    tool_constraints = {constraint.name for constraint in ConversationToolCall.__table__.constraints}
    tool_indexes = {index.name for index in ConversationToolCall.__table__.indexes}
    assert "uq_conversation_tool_calls_turn_step" in tool_constraints
    assert "ck_conversation_tool_calls_attempt_count_positive" in tool_constraints
    assert "ix_conversation_tool_calls_conversation_id" in tool_indexes
    assert "ix_conversation_tool_calls_turn_id" in tool_indexes


def test_conversation_request_schemas_trim_and_reject_untrusted_fields():
    assert CreateConversationRequest.model_validate({"title": "  Dinner  "}).title == "Dinner"
    request = SendConversationMessageRequest.model_validate(
        {"content": "  Find dinner  ", "client_request_id": str(uuid4())}
    )
    assert request.content == "Find dinner"

    with pytest.raises(ValidationError):
        SendConversationMessageRequest.model_validate(
            {
                "content": "Hello",
                "client_request_id": str(uuid4()),
                "user_id": str(uuid4()),
            }
        )


def test_event_payloads_are_typed_and_do_not_allow_confirmation_tokens():
    payload = TurnQueuedPayload.model_validate({"kind": "turn_queued", "turn_id": str(uuid4())})
    assert payload.kind == "turn_queued"

    with pytest.raises(ValidationError):
        ConfirmationRequiredPayload.model_validate(
            {
                "kind": "confirmation_required",
                "approval_id": str(uuid4()),
                "total_amount": "2100.00",
                "expires_at": "2026-12-24T10:00:00Z",
                "requires_high_value_confirmation": True,
                "confirmation_token": "must-not-be-persisted",
            }
        )
