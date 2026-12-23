from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SQLAlchemyEnum,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.common import TimestampMixin
from app.models.enums import OrderStatus


class Order(TimestampMixin, Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("total_amount >= 0", name="ck_orders_total_nonnegative"),
        CheckConstraint(
            "eta_minutes IS NULL OR eta_minutes >= 0",
            name="ck_orders_eta_minutes_nonnegative",
        ),
        CheckConstraint(
            "(delivery_latitude IS NULL AND delivery_longitude IS NULL) OR "
            "(delivery_latitude IS NOT NULL AND delivery_longitude IS NOT NULL "
            "AND delivery_latitude BETWEEN -90 AND 90 "
            "AND delivery_longitude BETWEEN -180 AND 180)",
            name="ck_orders_delivery_coordinate_pair_range",
        ),
        CheckConstraint(
            "restaurant_price_band BETWEEN 1 AND 4",
            name="ck_orders_restaurant_price_band_range",
        ),
        ForeignKeyConstraint(
            ["address_id", "user_id"],
            ["addresses.id", "addresses.user_id"],
            name="fk_orders_address_owner",
            ondelete="RESTRICT",
        ),
        UniqueConstraint("id", "user_id", name="uq_orders_id_user"),
        Index("ix_orders_user_status_created_at", "user_id", "status", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )
    restaurant_id: Mapped[str] = mapped_column(
        String(4),
        ForeignKey("restaurants.id", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    address_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        index=True,
        nullable=False,
    )
    status: Mapped[OrderStatus] = mapped_column(
        SQLAlchemyEnum(
            OrderStatus,
            name="order_status",
            values_callable=lambda enum_type: [member.value for member in enum_type],
        ),
        default=OrderStatus.PLACED,
        server_default=OrderStatus.PLACED.value,
        nullable=False,
    )
    total_amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        default=Decimal("0.00"),
        nullable=False,
    )
    notes: Mapped[str | None] = mapped_column(String(1000))
    eta_minutes: Mapped[int | None] = mapped_column()
    restaurant_name: Mapped[str] = mapped_column(String(200), nullable=False)
    restaurant_description: Mapped[str | None] = mapped_column(Text)
    restaurant_cuisine: Mapped[str | None] = mapped_column(String(100))
    restaurant_address: Mapped[str | None] = mapped_column(String(255))
    restaurant_city: Mapped[str | None] = mapped_column(String(100))
    restaurant_latitude: Mapped[Decimal] = mapped_column(Numeric(9, 6), nullable=False)
    restaurant_longitude: Mapped[Decimal] = mapped_column(
        Numeric(9, 6),
        nullable=False,
    )
    restaurant_rating: Mapped[Decimal | None] = mapped_column(Numeric(3, 2))
    restaurant_open_hours: Mapped[str] = mapped_column(String(32), nullable=False)
    restaurant_is_open: Mapped[bool] = mapped_column(Boolean, nullable=False)
    restaurant_price_band: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False,
    )
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    preparing_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    out_for_delivery_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    delivery_recipient_name: Mapped[str | None] = mapped_column(String(200))
    delivery_phone: Mapped[str | None] = mapped_column(String(32))
    delivery_address_line_1: Mapped[str | None] = mapped_column(String(255))
    delivery_address_line_2: Mapped[str | None] = mapped_column(String(255))
    delivery_city: Mapped[str | None] = mapped_column(String(100))
    delivery_state: Mapped[str | None] = mapped_column(String(100))
    delivery_postal_code: Mapped[str | None] = mapped_column(String(20))
    delivery_country: Mapped[str | None] = mapped_column(String(100))
    delivery_instructions: Mapped[str | None] = mapped_column(String(1000))
    delivery_latitude: Mapped[Decimal | None] = mapped_column(Numeric(9, 6))
    delivery_longitude: Mapped[Decimal | None] = mapped_column(Numeric(9, 6))

    user: Mapped["User"] = relationship(back_populates="orders")
    restaurant: Mapped["Restaurant"] = relationship()
    address: Mapped["Address"] = relationship(foreign_keys=lambda: [Order.address_id])
    items: Mapped[list["OrderItem"]] = relationship(
        back_populates="order",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class OrderItem(TimestampMixin, Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_order_items_quantity_positive"),
        CheckConstraint("unit_price >= 0", name="ck_order_items_price_nonnegative"),
        UniqueConstraint("order_id", "dish_id", name="uq_order_items_order_dish"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    order_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("orders.id", ondelete="CASCADE"),
        nullable=False,
    )
    dish_id: Mapped[str] = mapped_column(
        String(5),
        ForeignKey("dishes.id", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    dish_name: Mapped[str] = mapped_column(String(200), nullable=False)
    quantity: Mapped[int] = mapped_column(nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)

    order: Mapped[Order] = relationship(back_populates="items")
    dish: Mapped["Dish"] = relationship()