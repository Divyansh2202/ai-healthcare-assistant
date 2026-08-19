"""Test fixtures. Each test gets a clean in-file SQLite DB and no LLM."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator

import pytest

os.environ.setdefault("GOOGLE_API_KEY", "test-key-not-used")


@pytest.fixture()
def client() -> Iterator[object]:
    from fastapi.testclient import TestClient

    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.db.session as db_session
    from app.db.models import Base

    engine = create_engine(f"sqlite:///{path}", future=True)
    db_session._engine = engine
    db_session.SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    Base.metadata.create_all(engine)

    from app.main import app

    with TestClient(app) as c:
        yield c

    engine.dispose()
    os.unlink(path)


@pytest.fixture()
def db() -> Iterator[object]:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.models import Base

    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False, future=True)()
    yield session
    session.close()
    engine.dispose()
