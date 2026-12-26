from uuid import UUID

import anyio
from sqlalchemy.exc import SQLAlchemyError

from app import database
from app.mcp.auth import get_authenticated_user_id
from app.schemas.mcp_tools import (
    CancelOrderInput,
    CancelOrderOutput,
    PlaceOrderInput,
    PlaceOrderOutput,
    PreviewOrderInput,
    PreviewOrderOutput,
    TrackOrderInput,
    TrackOrderOutput,
)
from app.schemas.orders import OrderConfirmationToken, OrderNotes
from app.services.order_queries import get_user_order_read, preview_to_read
from app.services.orders import (
    EmptyCartError,
    HighValueConfirmationRequiredError,
    InvalidDeliveryAddressError,
    InvalidOrderConfirmationError,
    InvalidOrderTransitionError,
    MissingDeliveryCoordinatesError,
    MixedRestaurantCartError,
    OrderAddressNotFoundError,
    OrderGuardrailPolicyError,
    OrderDishUnavailableError,
    OrderNotFoundError,
    OrderOwnerNotFoundError,
    OrderRestaurantUnavailableError,
    OrderServiceError,
    StaleOrderPreviewError,
    cancel_order as cancel_user_order,
    create_order_preview,
    place_order as checkout_order,
)
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


def register_tools(server: MCPServer) -> None:
    @server.tool(
        name="preview_order",
        description=(
            "Preview the authenticated user's cart for an owned delivery address. "
            "Returns a short-lived confirmation token required to place the order."
        ),
        structured_output=True,
    )
    async def preview_order(
        address_id: UUID,
        notes: OrderNotes | None = None,
    ) -> PreviewOrderOutput:
        """Quote the cart and create a short-lived, single-use confirmation."""
        user_id = get_authenticated_user_id()
        request = PreviewOrderInput.model_validate(
            {"address_id": address_id, "notes": notes}
        )
        try:
            return await anyio.to_thread.run_sync(
                _create_order_preview,
                user_id,
                request.address_id,
                request.notes,
            )
        except OrderServiceError as error:
            raise ToolError(_order_error_message(error)) from None
        except SQLAlchemyError:
            raise ToolError("Order preview is temporarily unavailable.") from None

    @server.tool(
        name="place_order",
        description=(
            "Place an order using the authenticated user's valid preview "
            "confirmation token."
        ),
        structured_output=True,
    )
    async def place_order(
        address_id: UUID,
        confirmation_token: OrderConfirmationToken,
        notes: OrderNotes | None = None,
    ) -> PlaceOrderOutput:
        """Consume a preview confirmation and atomically place the order."""
        user_id = get_authenticated_user_id()
        request = PlaceOrderInput.model_validate(
            {
                "address_id": address_id,
                "confirmation_token": confirmation_token,
                "notes": notes,
            }
        )
        try:
            return await anyio.to_thread.run_sync(
                _place_order,
                user_id,
                request.address_id,
                request.confirmation_token,
                request.notes,
            )
        except OrderServiceError as error:
            raise ToolError(_order_error_message(error)) from None
        except SQLAlchemyError:
            raise ToolError("Order placement is temporarily unavailable.") from None

    @server.tool(
        name="track_order",
        description="Read an order and its snapshots if it belongs to the authenticated user.",
        structured_output=True,
    )
    async def track_order(order_id: UUID) -> TrackOrderOutput:
        """Return an owned order's status, snapshots, totals, and timestamps."""
        user_id = get_authenticated_user_id()
        request = TrackOrderInput.model_validate({"order_id": order_id})
        try:
            return await anyio.to_thread.run_sync(
                _track_order,
                user_id,
                request.order_id,
            )
        except OrderServiceError as error:
            raise ToolError(_order_error_message(error)) from None
        except SQLAlchemyError:
            raise ToolError("Order lookup is temporarily unavailable.") from None

    @server.tool(
        name="cancel_order",
        description="Cancel an owned order only while it remains in PLACED status.",
        structured_output=True,
    )
    async def cancel_order(order_id: UUID) -> CancelOrderOutput:
        """Cancel an owned, not-yet-accepted order."""
        user_id = get_authenticated_user_id()
        request = CancelOrderInput.model_validate({"order_id": order_id})
        try:
            return await anyio.to_thread.run_sync(
                _cancel_order,
                user_id,
                request.order_id,
            )
        except OrderServiceError as error:
            raise ToolError(_order_error_message(error)) from None
        except SQLAlchemyError:
            raise ToolError("Order cancellation is temporarily unavailable.") from None


def _create_order_preview(
    user_id: UUID,
    address_id: UUID,
    notes: str | None,
) -> PreviewOrderOutput:
    session = database.SessionLocal()
    try:
        preview = create_order_preview(
            session,
            user_id=user_id,
            address_id=address_id,
            notes=notes,
        )
        response = preview_to_read(preview)
        session.commit()
        return response
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _place_order(
    user_id: UUID,
    address_id: UUID,
    confirmation_token: str,
    notes: str | None,
) -> PlaceOrderOutput:
    session = database.SessionLocal()
    try:
        try:
            order = checkout_order(
                session,
                user_id=user_id,
                address_id=address_id,
                confirmation_token=confirmation_token,
                notes=notes,
            )
        except StaleOrderPreviewError:
            session.commit()
            raise

        response = get_user_order_read(
            session,
            user_id=user_id,
            order_id=order.id,
        )
        session.commit()
        return response
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _track_order(user_id: UUID, order_id: UUID) -> TrackOrderOutput:
    with database.SessionLocal() as session:
        return get_user_order_read(
            session,
            user_id=user_id,
            order_id=order_id,
        )


def _cancel_order(user_id: UUID, order_id: UUID) -> CancelOrderOutput:
    session = database.SessionLocal()
    try:
        cancel_user_order(session, user_id=user_id, order_id=order_id)
        response = get_user_order_read(
            session,
            user_id=user_id,
            order_id=order_id,
        )
        session.commit()
        return response
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _order_error_message(error: OrderServiceError) -> str:
    if isinstance(error, OrderNotFoundError):
        return "Order not found."
    if isinstance(error, OrderAddressNotFoundError):
        return "Delivery address not found."
    if isinstance(error, OrderOwnerNotFoundError):
        return "Order not found."
    if isinstance(error, OrderGuardrailPolicyError):
        return str(error)
    if isinstance(error, HighValueConfirmationRequiredError):
        return str(error)
    if isinstance(error, InvalidOrderConfirmationError):
        return "Order confirmation is invalid, expired, or already used."
    if isinstance(error, StaleOrderPreviewError):
        return str(error)
    if isinstance(error, InvalidOrderTransitionError):
        return str(error)
    if isinstance(
        error,
        (
            EmptyCartError,
            InvalidDeliveryAddressError,
            MissingDeliveryCoordinatesError,
            MixedRestaurantCartError,
            OrderDishUnavailableError,
            OrderRestaurantUnavailableError,
        ),
    ):
        return str(error)
    return "Order operation could not be completed."
