from enum import Enum


class DietType(str, Enum):
    VEG = "veg"
    JAIN = "jain"
    EGGETARIAN = "eggetarian"
    NONVEG = "nonveg"


class OrderStatus(str, Enum):
    PLACED = "PLACED"
    ACCEPTED = "ACCEPTED"
    PREPARING = "PREPARING"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


class ConversationStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ARCHIVED = "ARCHIVED"


class ConversationMessageRole(str, Enum):
    USER = "USER"
    ASSISTANT = "ASSISTANT"


class ConversationTurnStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ConversationEventType(str, Enum):
    TURN_QUEUED = "TURN_QUEUED"
    MESSAGE_DELTA = "MESSAGE_DELTA"
    TOOL_STARTED = "TOOL_STARTED"
    TOOL_RESULT = "TOOL_RESULT"
    CART_UPDATED = "CART_UPDATED"
    CONFIRMATION_REQUIRED = "CONFIRMATION_REQUIRED"
    ERROR = "ERROR"
    COMPLETED = "COMPLETED"


class ConversationApprovalStatus(str, Enum):
    PENDING = "PENDING"
    FIRST_CONFIRMED = "FIRST_CONFIRMED"
    HIGH_VALUE_CONFIRMED = "HIGH_VALUE_CONFIRMED"
    CONSUMED = "CONSUMED"
    EXPIRED = "EXPIRED"
    INVALIDATED = "INVALIDATED"


class ToolSideEffectClass(str, Enum):
    READ_ONLY = "READ_ONLY"
    MUTATING = "MUTATING"
    IRREVERSIBLE = "IRREVERSIBLE"


class ToolCallStatus(str, Enum):
    STARTED = "STARTED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"
