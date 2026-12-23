from fastapi.testclient import TestClient

from app.database import get_db
from app.main import app


class UnusedSession:
    def scalar(self, statement):
        raise AssertionError("Invalid query parameters must not reach the database.")

    def scalars(self, statement):
        raise AssertionError("Invalid query parameters must not reach the database.")


def test_restaurant_and_menu_query_validation_returns_422():
    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = lambda: UnusedSession()
    try:
        with TestClient(app) as client:
            invalid_requests = [
                "/api/restaurants?limit=0",
                "/api/restaurants?offset=-1",
                "/api/restaurants?min_rating=5.1",
                "/api/restaurants?price_band=5",
                "/api/restaurants?available=maybe",
                "/api/restaurants?unexpected=value",
                "/api/restaurants/R001/menu?veg_type=chicken",
                "/api/restaurants/R001/menu?jain_friendly=maybe",
                "/api/restaurants/R001/menu?max_price=-1",
                "/api/restaurants/R001/menu?exclude_allergens=",
            ]

            for path in invalid_requests:
                response = client.get(path)
                assert response.status_code == 422, path
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
