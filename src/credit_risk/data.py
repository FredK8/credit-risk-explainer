"""Raw Home Credit tables: schema contracts, CSV reading and exact parquet copies.

Directories are passed in, so tests run on a temporary folder without the Kaggle data.
Usage: ``uv run python -m credit_risk.data`` writes ``data/processed/<table>.parquet``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import pandas as pd

# src/credit_risk/data.py -> the repo root; holds because uv installs the project editable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The applicant id (unique per row of application_train) and the label (1 = default).
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"


@dataclass(frozen=True)
class DataPaths:
    """Where the raw CSV files live and where their parquet copies go."""

    raw_dir: Path
    processed_dir: Path

    @classmethod
    def default(cls, root: Path = PROJECT_ROOT) -> DataPaths:
        """Project layout: ``<root>/data/raw`` and ``<root>/data/processed``."""
        data_dir = root / "data"
        return cls(raw_dir=data_dir / "raw", processed_dir=data_dir / "processed")


@dataclass(frozen=True)
class TableSpec:
    """Contract for one raw table: file name and required columns with explicit dtypes.

    ``frozen=True`` blocks re-assigning fields, but not changing a dict held in a field,
    so ``__post_init__`` replaces ``dtypes`` with a read-only copy. ``dtypes`` is left out
    of the hash because a mapping is unhashable; equality still compares it. Use
    ``dict(spec.dtypes)`` where a real dict is needed (pandas, JSON, ``dataclasses.asdict``).
    """

    name: str
    filename: str
    dtypes: Mapping[str, str] = field(hash=False)

    def __post_init__(self) -> None:
        # Copy, so the caller's dict cannot change the spec later, and wrap the copy read-only.
        object.__setattr__(self, "dtypes", MappingProxyType(dict(self.dtypes)))

    def __reduce__(self) -> tuple[type[TableSpec], tuple[str, str, dict[str, str]]]:
        # pickle and deepcopy cannot copy a mappingproxy: rebuild the spec from a plain dict.
        return (type(self), (self.name, self.filename, dict(self.dtypes)))

    @property
    def required_columns(self) -> tuple[str, ...]:
        """Columns the file must contain: the keys of ``dtypes``."""
        return tuple(self.dtypes)


APPLICATION_TRAIN = TableSpec(
    name="application_train",
    filename="application_train.csv",
    dtypes={ID_COLUMN: "int32", TARGET_COLUMN: "int8"},
)
BUREAU = TableSpec(
    name="bureau",
    filename="bureau.csv",
    dtypes={ID_COLUMN: "int32", "SK_ID_BUREAU": "int32"},
)
RAW_TABLES: tuple[TableSpec, ...] = (APPLICATION_TRAIN, BUREAU)


@dataclass(frozen=True)
class SavedTable:
    """Summary of one parquet copy written to disk."""

    name: str
    path: Path
    n_rows: int
    n_cols: int


class CsvTableReader:
    """Reads raw CSV tables from one directory and enforces their TableSpec."""

    def __init__(self, raw_dir: Path) -> None:
        self._raw_dir = raw_dir

    def path_for(self, spec: TableSpec) -> Path:
        """Location of the raw CSV for ``spec``."""
        return self._raw_dir / spec.filename

    def read(self, spec: TableSpec, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Read the table with the spec's dtypes.

        ``columns`` limits which columns are loaded; the spec's required columns are always
        loaded and checked. ``None`` loads every column.
        """
        path = self.path_for(spec)
        usecols = _columns_to_load(spec, columns)
        _require_file(path)
        _require_columns(path, spec.required_columns if usecols is None else usecols)
        df = _parse_csv(path, spec, usecols)
        _require_rectangular(path, df)
        return df


class ParquetStore:
    """Saves and loads parquet copies of tables in one directory."""

    def __init__(self, processed_dir: Path) -> None:
        self._processed_dir = processed_dir

    def path_for(self, spec: TableSpec) -> Path:
        """Location of the parquet copy for ``spec``."""
        return self._processed_dir / f"{spec.name}.parquet"

    def save(self, spec: TableSpec, df: pd.DataFrame) -> SavedTable:
        """Write ``df`` as the parquet copy of ``spec``."""
        path = self.path_for(spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        # index=None: a RangeIndex is stored as metadata, any other index as columns.
        df.to_parquet(path, index=None)
        n_rows, n_cols = df.shape
        return SavedTable(name=spec.name, path=path, n_rows=n_rows, n_cols=n_cols)

    def load(self, spec: TableSpec) -> pd.DataFrame:
        """Read the parquet copy of ``spec``."""
        return pd.read_parquet(self.path_for(spec))


def copy_raw_to_parquet(
    reader: CsvTableReader,
    store: ParquetStore,
    specs: Iterable[TableSpec] = RAW_TABLES,
) -> list[SavedTable]:
    """Copy raw tables to parquet unchanged.

    Every table is read and checked before any file is written, so a broken or missing
    input leaves the existing parquet copies untouched.
    """
    frames = [(spec, reader.read(spec)) for spec in specs]
    return [store.save(spec, frame) for spec, frame in frames]


def _columns_to_load(spec: TableSpec, columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        raise TypeError("columns must be a list of column names, not a single string")
    # Required columns first; dict.fromkeys drops repeated names and keeps the order.
    return list(dict.fromkeys([*spec.required_columns, *columns]))


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. See README (Data) for the expected raw files.")


def _require_columns(path: Path, columns: Iterable[str]) -> None:
    # pandas ignores dtype keys for absent columns, so read the header (nrows=0) and check it.
    try:
        header = set(pd.read_csv(path, nrows=0).columns)
    except ValueError as err:  # e.g. an empty file, or a file that is not UTF-8
        raise ValueError(f"{path.name}: cannot read the header: {err}") from err
    missing = sorted(set(columns) - header)
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")


def _parse_csv(path: Path, spec: TableSpec, usecols: list[str] | None) -> pd.DataFrame:
    try:
        # low_memory=False: types from the whole file; dict(): pandas rejects the read-only view.
        return pd.read_csv(path, dtype=dict(spec.dtypes), usecols=usecols, low_memory=False)
    except (ValueError, OverflowError) as err:  # e.g. an empty id, or a value too big
        raise ValueError(f"{path.name}: cannot read {dict(spec.dtypes)}: {err}") from err


def _require_rectangular(path: Path, df: pd.DataFrame) -> None:
    # Rows longer than the header become an index and shift every value under the wrong column.
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError(f"{path.name}: rows have more fields than the header")


def main() -> None:
    """Write parquet copies of the raw tables; print only names, shapes and paths."""
    paths = DataPaths.default()
    reader = CsvTableReader(paths.raw_dir)
    store = ParquetStore(paths.processed_dir)
    for saved in copy_raw_to_parquet(reader, store):
        location = saved.path.relative_to(PROJECT_ROOT)
        print(f"{saved.name}: {saved.n_rows:,} rows x {saved.n_cols} cols -> {location}")


if __name__ == "__main__":
    main()
