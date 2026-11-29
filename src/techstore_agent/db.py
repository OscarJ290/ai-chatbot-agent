"""SQLite storage for synthetic orders, leads and tickets."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"


def init_db(path: Path) -> None:
    """Create the tables and load the synthetic orders. Safe to run again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = (DATA_DIR / "schema.sql").read_text(encoding="utf-8")
    seed = (DATA_DIR / "seed.sql").read_text(encoding="utf-8")
    connection = sqlite3.connect(path)
    try:
        connection.executescript(schema)
        connection.executescript(seed)
        connection.commit()
    finally:
        connection.close()


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Open an existing database, commit on success and always close it.

    The database is never created here, so a wrong path fails loudly.
    """
    uri = f"{path.resolve().as_uri()}?mode=rw"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()
