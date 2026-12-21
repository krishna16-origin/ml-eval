"""
SQLAlchemy engine + session management.

Works with SQLite out of the box (no server needed, good for local dev and
the no-Docker deployment the user asked for) and with PostgreSQL by just
changing DATABASE_URL in the environment.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config import settings

connect_args = {}
if settings.DATABASE_URL.startswith("sqlite"):
    # Needed for SQLite + FastAPI's threaded request handling
    connect_args = {"check_same_thread": False}

engine = create_engine(settings.DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency that yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables. Called once on app startup."""
    # Import models here so they're registered on Base.metadata before create_all
    from app.models import answer, experiment, secret  # noqa: F401

    Base.metadata.create_all(bind=engine)
