from decimal import Decimal

from sqlalchemy import Boolean, CheckConstraint, Index, Numeric, SmallInteger, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.models.common import TimestampMixin


class Restaurant(TimestampMixin, Base):
    __tablename__ = "restaurants"
    __table_args__ = (
        CheckConstraint(
            "rating IS NULL OR (rating >= 0 AND rating <= 5)",
            name="ck_restaurants_rating_range",
        ),
        CheckConstraint(
            "price_band BETWEEN 1 AND 4",
            name="ck_restaurants_price_band_range",
        ),
        Index(
            "ix_restaurants_open_city_cuisine_rating",
            "city",
            "cuisine",
            "rating",
            postgresql_where=text("is_active AND is_open"),
        ),
        Index(
            "ix_restaurants_open_cuisine",
            "cuisine",
            postgresql_where=text("is_active AND is_open"),
        ),
        Index(
            "ix_restaurants_open_rating",
            "rating",
            postgresql_where=text("is_active AND is_open"),
        ),
    )

    id: Mapped[str] = mapped_column(String(4), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    cuisine: Mapped[str | None] = mapped_column(String(100))
    address: Mapped[str | None] = mapped_column(String(255))
    city: Mapped[str | None] = mapped_column(String(100))
    lat: Mapped[Decimal] = mapped_column(Numeric(9, 6), nullable=False)
    lng: Mapped[Decimal] = mapped_column(Numeric(9, 6), nullable=False)
    rating: Mapped[Decimal | None] = mapped_column(Numeric(3, 2))
    open_hours: Mapped[str] = mapped_column(String(32), nullable=False)
    is_open: Mapped[bool] = mapped_column(Boolean, nullable=False)
    price_band: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    dishes: Mapped[list["Dish"]] = relationship(back_populates="restaurant")
