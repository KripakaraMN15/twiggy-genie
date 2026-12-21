
from fastapi import FastAPI
from sqlalchemy import text

from app.database import engine

app = FastAPI(title="Twiggy Genie API")


@app.get("/")
def health_check():
    return {"status": "healthy", "service": "Twiggy Commerce API"}


@app.get("/health/db")
def database_health():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return {"status": "healthy", "database": "connected"}
