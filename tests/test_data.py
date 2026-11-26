"""Tests for credit_risk.data.

The synthetic tests write tiny made-up CSV files to tmp_path and always run, also in CI.
TestApplicationTrainData checks the real Kaggle file and is skipped when data/raw is absent.
"""

import copy
import pickle
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest

from credit_risk.data import (
    APPLICATION_TRAIN,
    BUREAU,
    PROJECT_ROOT,
    CsvTableReader,
    DataPaths,
    ParquetStore,
    TableSpec,
    copy_raw_to_parquet,
)

# Made-up rows with small ids. One income is empty to cover NaN in a float column.
APPLICATION_CSV = (
    "SK_ID_CURR,TARGET,NAME_CONTRACT_TYPE,AMT_INCOME_TOTAL\n"
    "1,0,Cash loans,1000.0\n"
    "2,1,Revolving loans,\n"
    "3,0,Cash loans,2500.5\n"
)
BUREAU_CSV = (
    "SK_ID_CURR,SK_ID_BUREAU,CREDIT_ACTIVE\n"
    "1,10,Closed\n"
    "1,11,Active\n"
    "2,12,Active\n"
)


def write_csv(directory: Path, filename: str, text: str) -> None:
    (directory / filename).write_text(text, encoding="utf-8")


@pytest.fixture
def toy_spec() -> TableSpec:
    return TableSpec("toy", "toy.csv", {"ID": "int32"})


class TestDataPaths:
    def test_default_layout_is_under_repo_root(self) -> None:
        paths = DataPaths.default()
        assert (PROJECT_ROOT / "pyproject.toml").is_file()
        assert paths.raw_dir == PROJECT_ROOT / "data" / "raw"
        assert paths.processed_dir == PROJECT_ROOT / "data" / "processed"


class TestTableSpec:
    def test_fields_cannot_be_reassigned(self, toy_spec: TableSpec) -> None:
        with pytest.raises(FrozenInstanceError):
            toy_spec.name = "other"  # type: ignore[misc]

    def test_dtypes_are_read_only(self, toy_spec: TableSpec) -> None:
        with pytest.raises(TypeError):
            toy_spec.dtypes["ID"] = "float64"  # type: ignore[index]

    def test_dtypes_are_copied_from_the_input(self) -> None:
        source = {"ID": "int32"}
        spec = TableSpec("toy", "toy.csv", source)
        source["ID"] = "float64"
        assert spec.dtypes["ID"] == "int32"

    def test_equal_specs_are_equal_and_hash_equal(self, toy_spec: TableSpec) -> None:
        twin = TableSpec("toy", "toy.csv", {"ID": "int32"})
        assert toy_spec == twin
        assert hash(toy_spec) == hash(twin)

    def test_survives_pickle_and_deepcopy(self, toy_spec: TableSpec) -> None:
        for clone in (pickle.loads(pickle.dumps(toy_spec)), copy.deepcopy(toy_spec)):
            assert clone == toy_spec
            assert isinstance(clone.dtypes, MappingProxyType)


class TestCsvTableReader:
    @pytest.mark.parametrize(
        ("spec", "csv_text"),
        [(APPLICATION_TRAIN, APPLICATION_CSV), (BUREAU, BUREAU_CSV)],
        ids=["application_train", "bureau"],
    )
    def test_applies_the_spec_dtypes(self, tmp_path: Path, spec: TableSpec, csv_text: str) -> None:
        write_csv(tmp_path, spec.filename, csv_text)
        df = CsvTableReader(tmp_path).read(spec)
        actual = {column: str(df[column].dtype) for column in spec.required_columns}
        assert actual == dict(spec.dtypes)

    def test_columns_always_include_the_required_ones(self, tmp_path: Path) -> None:
        write_csv(tmp_path, APPLICATION_TRAIN.filename, APPLICATION_CSV)
        df = CsvTableReader(tmp_path).read(APPLICATION_TRAIN, columns=["AMT_INCOME_TOTAL"])
        assert list(df.columns) == ["SK_ID_CURR", "TARGET", "AMT_INCOME_TOTAL"]

    def test_columns_as_a_single_string_raise(self, tmp_path: Path) -> None:
        write_csv(tmp_path, APPLICATION_TRAIN.filename, APPLICATION_CSV)
        with pytest.raises(TypeError, match="not a single string"):
            CsvTableReader(tmp_path).read(APPLICATION_TRAIN, columns="TARGET")

    def test_missing_required_column_raises(self, tmp_path: Path) -> None:
        write_csv(tmp_path, APPLICATION_TRAIN.filename, "SK_ID_CURR,AMT_INCOME_TOTAL\n1,1000.0\n")
        with pytest.raises(ValueError, match=r"missing required columns: \['TARGET'\]"):
            CsvTableReader(tmp_path).read(APPLICATION_TRAIN)

    def test_empty_id_raises(self, tmp_path: Path) -> None:
        write_csv(tmp_path, APPLICATION_TRAIN.filename, "SK_ID_CURR,TARGET\n1,0\n,1\n")
        with pytest.raises(ValueError, match="cannot read .*NA values"):
            CsvTableReader(tmp_path).read(APPLICATION_TRAIN)

    def test_rows_longer_than_header_raise(self, tmp_path: Path) -> None:
        write_csv(tmp_path, APPLICATION_TRAIN.filename, "SK_ID_CURR,TARGET\n7,1,0\n8,2,1\n")
        with pytest.raises(ValueError, match="more fields than the header"):
            CsvTableReader(tmp_path).read(APPLICATION_TRAIN)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="See README"):
            CsvTableReader(tmp_path).read(APPLICATION_TRAIN)


class TestParquetStore:
    def test_keeps_a_non_default_index(self, tmp_path: Path, toy_spec: TableSpec) -> None:
        df = pd.DataFrame({"ID": [3, 1], "AMOUNT": [1.5, 2.0]}).set_index("ID")
        store = ParquetStore(tmp_path)
        store.save(toy_spec, df)
        pd.testing.assert_frame_equal(store.load(toy_spec), df)


class TestCopyRawToParquet:
    def test_roundtrip_is_exact(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        write_csv(raw_dir, APPLICATION_TRAIN.filename, APPLICATION_CSV)
        write_csv(raw_dir, BUREAU.filename, BUREAU_CSV)
        reader = CsvTableReader(raw_dir)
        store = ParquetStore(tmp_path / "processed")

        saved = copy_raw_to_parquet(reader, store)

        summary = [(table.name, table.n_rows, table.n_cols) for table in saved]
        assert summary == [("application_train", 3, 4), ("bureau", 3, 3)]
        for spec in (APPLICATION_TRAIN, BUREAU):
            pd.testing.assert_frame_equal(store.load(spec), reader.read(spec))

    def test_writes_nothing_when_a_table_fails(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        write_csv(raw_dir, APPLICATION_TRAIN.filename, APPLICATION_CSV)  # bureau.csv is missing
        store = ParquetStore(tmp_path / "processed")

        with pytest.raises(FileNotFoundError):
            copy_raw_to_parquet(CsvTableReader(raw_dir), store)

        assert not store.path_for(APPLICATION_TRAIN).exists()


@dataclass(frozen=True)
class ApplicationSummary:
    """Aggregates of the real application_train.csv.

    It holds no raw rows, so pytest can print it in a failure report without exposing data.
    """

    n_rows: int
    n_duplicate_ids: int
    target_values: tuple[int, ...]
    default_rate: float


@pytest.fixture(scope="module")
def application_summary() -> ApplicationSummary:
    """Read SK_ID_CURR and TARGET once per module and keep only aggregates.

    Only TestApplicationTrainData requests it, so it never runs when that class is skipped.
    """
    reader = CsvTableReader(DataPaths.default().raw_dir)
    app = reader.read(APPLICATION_TRAIN, columns=["SK_ID_CURR", "TARGET"])
    return ApplicationSummary(
        n_rows=len(app),
        n_duplicate_ids=int(app["SK_ID_CURR"].duplicated().sum()),
        target_values=tuple(sorted(app["TARGET"].unique().tolist())),
        default_rate=float(app["TARGET"].mean()),
    )


@pytest.mark.skipif(
    not DataPaths.default().raw_dir.is_dir(),
    reason="data/raw not found (Kaggle data absent, e.g. in CI)",
)
class TestApplicationTrainData:
    """Checks on the real application_train.csv, made on aggregates only."""

    def test_one_row_per_applicant(self, application_summary: ApplicationSummary) -> None:
        assert application_summary.n_duplicate_ids == 0

    def test_target_is_binary(self, application_summary: ApplicationSummary) -> None:
        assert application_summary.target_values == (0, 1)

    def test_default_rate_between_7_and_9_percent(
        self, application_summary: ApplicationSummary
    ) -> None:
        assert 0.07 <= application_summary.default_rate <= 0.09
