import os
from pathlib import Path
from typing import Dict, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


def get_database_url() -> str:
    """Return a SQLAlchemy database URL.

    Defaults to a local SQLite database for easy setup.
    """
    db_path = Path(__file__).resolve().parents[1] / "database" / "customer_churn_db.sqlite"
    return f"sqlite:///{db_path}"


def get_engine() -> Engine:
    url = get_database_url()
    engine = create_engine(url, future=True)
    return engine


def execute_sql_file(engine: Engine, sql_path: Path) -> None:
    with open(sql_path, "r", encoding="utf-8") as fh:
        sql_text = fh.read()
    with engine.begin() as conn:
        for statement in sql_text.split(";"):
            cleaned = statement.strip()
            if cleaned:
                conn.execute(text(cleaned))


def create_database() -> None:
    engine = get_engine()
    sql_path = Path(__file__).resolve().parents[1] / "database" / "schema.sql"
    execute_sql_file(engine, sql_path)
    print(f"Database prepared at {get_database_url()}")
