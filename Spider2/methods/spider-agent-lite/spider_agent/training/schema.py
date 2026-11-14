"""Table and column names of a task's database, read from the task folder.

BigQuery / Snowflake tasks ship ``DDL.csv`` files (table_name, ddl); local tasks ship
a SQLite file. Names are returned lower-cased. An empty schema means "unknown": callers
skip their existence checks instead of failing.
"""
import csv
import logging
import os
import re
import sqlite3
from typing import Dict, List, Set

logger = logging.getLogger("spider_agent.schema")

_DDL_COLUMN_RE = re.compile(
    r"[`\"]?([A-Za-z_]\w*)[`\"]?\s+"
    r"(?:ARRAY\s*<|STRUCT\s*<|RECORD|STRING|VARCHAR|TEXT|CHAR|INT64|INTEGER|INT|BIGINT|SMALLINT|"
    r"FLOAT64|FLOAT|DOUBLE|REAL|NUMERIC|BIGNUMERIC|DECIMAL|NUMBER|BOOL|BOOLEAN|DATE|DATETIME|"
    r"TIMESTAMP\w*|TIME|BYTES|BINARY|GEOGRAPHY|JSON|VARIANT|OBJECT)\b",
    re.IGNORECASE,
)
_SQLITE_SUFFIXES = (".sqlite", ".db", ".sqlite3")


def _from_ddl_csv(path: str, tables: Set[str], columns: Set[str]) -> None:
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("table_name") or "").strip()
            if name:
                tables.add(name.lower())
            ddl = row.get("ddl") or row.get("DDL") or ""
            body = ddl[ddl.find("(") + 1:] if "(" in ddl else ddl
            for col in _DDL_COLUMN_RE.findall(body):
                columns.add(col.lower())


def _from_sqlite(path: str, tables: Set[str], columns: Set[str]) -> None:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")]
        for name in names:
            tables.add(name.lower())
            for r in con.execute(f'PRAGMA table_info("{name}")'):
                columns.add(str(r[1]).lower())
    finally:
        con.close()


def load_task_schema(task_dir: str) -> Dict[str, List[str]]:
    """{"tables": [...], "columns": [...]} for the database files under ``task_dir``."""
    tables: Set[str] = set()
    columns: Set[str] = set()
    if task_dir and os.path.isdir(task_dir):
        for root, _dirs, files in os.walk(task_dir):
            for f in files:
                path = os.path.join(root, f)
                try:
                    if f == "DDL.csv":
                        _from_ddl_csv(path, tables, columns)
                    elif f.lower().endswith(_SQLITE_SUFFIXES):
                        _from_sqlite(path, tables, columns)
                except Exception as e:
                    logger.warning(f"Could not read schema from {path}: {e}")
    return {"tables": sorted(tables), "columns": sorted(columns)}
