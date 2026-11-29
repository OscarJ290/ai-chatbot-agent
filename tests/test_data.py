"""Data files: valid, bilingual, synthetic and always read as UTF-8."""

import json
import os
import sqlite3
import subprocess
import sys

import pytest

from techstore_agent.db import DATA_DIR, connect, init_db


def test_faq_entries_are_bilingual():
    entries = json.loads((DATA_DIR / "faq.json").read_text(encoding="utf-8"))

    assert entries
    assert len({entry["id"] for entry in entries}) == len(entries)
    for entry in entries:
        for language in ("es", "en"):
            assert entry[language]["question"].strip()
            assert entry[language]["answer"].strip()


def test_init_db_seeds_orders_and_can_run_twice(db_path):
    init_db(db_path)

    with connect(db_path) as connection:
        ids = [row[0] for row in connection.execute("SELECT order_id FROM orders ORDER BY order_id")]

    assert ids == [f"TS{number}" for number in range(10234, 10240)]


def test_seed_keeps_accents(db_path):
    with connect(db_path) as connection:
        item = connection.execute("SELECT item FROM orders WHERE order_id = 'TS10234'").fetchone()[0]

    assert item == "Audífonos inalámbricos Demo X1"


def test_connect_does_not_create_a_missing_database(tmp_path):
    missing = tmp_path / "missing.db"

    with pytest.raises(sqlite3.OperationalError):
        with connect(missing):
            pass

    assert not missing.exists()


def test_database_files_are_read_with_an_explicit_encoding(tmp_path):
    """Issue 9: reading a data file without an encoding breaks accents on Windows."""
    code = (
        "import sys, warnings; from pathlib import Path; "
        "from techstore_agent.db import init_db; "
        "warnings.simplefilter('error', EncodingWarning); "
        "init_db(Path(sys.argv[1]))"
    )

    result = subprocess.run(
        [sys.executable, "-X", "warn_default_encoding", "-c", code, str(tmp_path / "s.db")],
        capture_output=True,
        env={**os.environ, "PYTHONUTF8": "0"},
    )

    assert result.returncode == 0, result.stderr.decode(errors="replace")
