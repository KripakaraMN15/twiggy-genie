from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.common import TimestampMixin


class Cart(TimestampMixin, Base):
    __tablename__ = "carts"
    __table_args__ = (
        CheckConstraint("revision >= 0", name="ck_carts_revision_nonnegative"),
        UniqueConstraint("id", "user_id", name="uq_carts_id_user"),
        UniqueConstraint("id", "restaurant_id", name="uq_carts_id_restaurant"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    restaurant_id: Mapped[str | None] = mapped_column(
        ForeignKey("restaurants.id", ondelete="RESTRICT"),
    )
    revision: Mapped[int] = mapped_column(
        Integer,
        default=0,
        server_default=text("0"),
        nullable=False,
    )

    user: Mapped["User"] = relationship(back_populates="cart")
    restaurant: Mapped["Restaurant | None"] = relationship()
    items: Mapped[list["CartItem"]] = relationship(
        back_populates="cart",
        cascade="all, delete-orphan",
        passive_deletes=True,
        primaryjoin="and_(Cart.id == CartItem.cart_id, "
        "Cart.restaurant_id == CartItem.restaurant_id)",
        foreign_keys="[CartItem.cart_id, CartItem.restaurant_id]",
        overlaps="dish",
    )


class CartItem(TimestampMixin, Base):
    __tablename__ = "cart_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_cart_items_quantity_positive"),
        UniqueConstraint("cart_id", "dish_id", name="uq_cart_items_cart_dish"),
        ForeignKeyConstraint(
            ["cart_id", "restaurant_id"],
            ["carts.id", "carts.restaurant_id"],
            name="fk_cart_items_cart_restaurant",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["dish_id", "restaurant_id"],
            ["dishes.id", "dishes.restaurant_id"],
            name="fk_cart_items_dish_restaurant",
            ondelete="RESTRICT",
        ),
        Index("ix_cart_items_dish_restaurant", "dish_id", "restaurant_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    cart_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )
    dish_id: Mapped[str] = mapped_column(
        String(5),
        nullable=False,
    )
    restaurant_id: Mapped[str] = mapped_column(String(4), nullable=False)
    quantity: Mapped[int] = mapped_column(default=1, nullable=False)

    cart: Mapped[Cart] = relationship(
        back_populates="items",
        primaryjoin="and_(Cart.id == CartItem.cart_id, "
        "Cart.restaurant_id == CartItem.restaurant_id)",
        foreign_keys="[CartItem.cart_id, CartItem.restaurant_id]",
        overlaps="dish",
    )
    dish: Mapped["Dish"] = relationship(
        primaryjoin="and_(Dish.id == CartItem.dish_id, "
        "Dish.restaurant_id == CartItem.restaurant_id)",
        foreign_keys="[CartItem.dish_id, CartItem.restaurant_id]",
        overlaps="cart,items",
    )