from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.common import TimestampMixin


class OrderConfirmation(TimestampMixin, Base):
    __tablename__ = "order_confirmations"
    __table_args__ = (
        CheckConstraint(
            "cart_revision >= 0",
            name="ck_order_confirmations_cart_revision_nonnegative",
        ),
        ForeignKeyConstraint(
            ["cart_id", "user_id"],
            ["carts.id", "carts.user_id"],
            name="fk_order_confirmations_cart_owner",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["order_id", "user_id"],
            ["orders.id", "orders.user_id"],
            name="fk_order_confirmations_order_owner",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["address_id", "user_id"],
            ["addresses.id", "addresses.user_id"],
            name="fk_order_confirmations_address_owner",
            ondelete="CASCADE",
        ),
        Index(
            "ix_order_confirmations_unused_expiry",
            "expires_at",
            postgresql_where=text("used_at IS NULL"),
        ),
        Index("ix_order_confirmations_address_id", "address_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    cart_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    cart_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    address_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    preview_fingerprint: Mapped[str | None] = mapped_column(String(64))
    order_id: Mapped[UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        nullable=True,
        index=True,
    )
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    cart: Mapped["Cart"] = relationship(foreign_keys=lambda: [OrderConfirmation.cart_id])
    order: Mapped["Order | None"] = relationship(
        foreign_keys=lambda: [OrderConfirmation.order_id],
    )
    user: Mapped["User"] = relationship(
        back_populates="order_confirmations",
    )