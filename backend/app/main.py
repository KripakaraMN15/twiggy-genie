
from fastapi import FastAPI
from sqlalchemy import text

from app.api.auth import router as auth_router
from app.api.cart import router as cart_router
from app.api.catalog import router as catalog_router
from app.api.conversations import router as conversations_router
from app.api.evaluator import router as evaluator_router
from app.api.orders import router as orders_router
from app.api.users import router as users_router
from app.database import engine

app = FastAPI(title="Twiggy Genie API")
app.include_router(auth_router)
app.include_router(cart_router)
app.include_router(catalog_router)
app.include_router(conversations_router)
app.include_router(evaluator_router)
app.include_router(orders_router)
app.include_router(users_router)


@app.get("/")
def health_check():
    return {"status": "healthy", "service": "Twiggy Commerce API"}


@app.get("/health/db")
def database_health():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return {"status": "healthy", "database": "connected"}
