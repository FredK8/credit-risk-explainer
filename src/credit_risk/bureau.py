"""Stage 3 plumbing: bureau aggregates from ``sql/bureau_features.sql``, joined onto the
application rows.

The SQL is Andrew's. It reads a table called ``bureau`` (no file paths) and returns one row
per SK_ID_CURR that has bureau records. This module only runs it and joins the result:

- ``read_bureau_sql``: the query text, or None while the file is missing or holds only
  comments and whitespace (the experiment is then skipped).
- ``run_bureau_sql``: registers a bureau DataFrame as ``bureau`` in a fresh in-memory DuckDB
  connection, runs the query and checks one row per SK_ID_CURR.
- ``join_bureau_features``: LEFT JOIN onto the application frame on SK_ID_CURR, plus the 0/1
  flag ``has_bureau``. Every application row stays, in its order; applicants without bureau
  records get missing features and has_bureau = 0.

No leakage: each value comes from one applicant's own bureau records and nothing is fitted on
other applicants, so the join can run on the whole application table before the split. How
missing and negative values are then treated is a model choice (``features.CleanBureau``).

DuckDB 2.0: ``con.sql(query).df()`` returns a pandas frame (checked on the installed 2.0.1).
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from credit_risk.data import ID_COLUMN, PROJECT_ROOT

BUREAU_SQL_PATH = PROJECT_ROOT / "sql" / "bureau_features.sql"
BUREAU_TABLE = "bureau"  # the name the SQL reads (FROM bureau)
HAS_BUREAU = "has_bureau"
# The columns Andrew's SQL returns besides SK_ID_CURR (sql/bureau_features.sql).
BUREAU_FEATURES: tuple[str, ...] = (
    "BUREAU_CREDIT_COUNT",
    "BUREAU_ACTIVE_COUNT",
    "BUREAU_MAX_OVERDUE_DAYS",
    "BUREAU_TOTAL_DEBT",
)
TOTAL_DEBT = "BUREAU_TOTAL_DEBT"

_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


def read_bureau_sql(path: Path = BUREAU_SQL_PATH) -> str | None:
    """The query in ``path``, or None if the file is missing or has no SQL besides comments."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    code = _LINE_COMMENT.sub("", _BLOCK_COMMENT.sub("", text))
    return text if code.strip() else None


def run_bureau_sql(bureau: pd.DataFrame, sql: str) -> pd.DataFrame:
    """Run ``sql`` on ``bureau`` registered as the table "bureau"; one row per SK_ID_CURR.

    A fresh in-memory connection per call, so no table from an earlier run can leak in.
    Raises ValueError if the result has no SK_ID_CURR column or repeats an applicant.
    """
    with duckdb.connect() as con:
        con.register(BUREAU_TABLE, bureau)
        features = con.sql(sql).df()
    if ID_COLUMN not in features.columns:
        raise ValueError(f"the bureau query must return {ID_COLUMN}")
    repeated = features[ID_COLUMN].duplicated()
    if repeated.any():
        raise ValueError(
            f"the bureau query returned {int(repeated.sum()):,} repeated {ID_COLUMN} values; "
            "it must give one row per applicant"
        )
    return features


def join_bureau_features(application: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """LEFT JOIN of ``features`` (one row per SK_ID_CURR) onto ``application`` on SK_ID_CURR,
    with the int8 flag has_bureau (1 when the applicant has a row in ``features``).

    The result has exactly the application's rows, in the same order; feature columns are
    missing for applicants without bureau records. Raises if a feature column would overwrite
    an application column.
    """
    clash = sorted((set(features.columns) - {ID_COLUMN}) & (set(application.columns) | {HAS_BUREAU}))
    if clash:
        raise ValueError(f"bureau columns {clash} already exist in the application frame")
    # The query's ids come back as int64; cast them to the application's id dtype, so the
    # joined SK_ID_CURR keeps that dtype.
    features = features.astype({ID_COLUMN: application[ID_COLUMN].dtype})
    joined = application.merge(
        features, on=ID_COLUMN, how="left", validate="one_to_one", indicator=HAS_BUREAU
    )
    joined[HAS_BUREAU] = (joined[HAS_BUREAU] == "both").astype("int8")
    joined.index = application.index
    return joined
