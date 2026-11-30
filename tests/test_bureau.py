"""Tests for credit_risk.bureau and the bureau cleaning step, on tiny synthetic frames.

Structure only (one row per SK_ID_CURR, rows and ids kept, has_bureau right); the queries
are toy queries written for these tests, not sql/bureau_features.sql.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.bureau import (
    BUREAU_FEATURES,
    HAS_BUREAU,
    join_bureau_features,
    read_bureau_sql,
    run_bureau_sql,
)
from credit_risk.data import BUREAU, DataPaths, ParquetStore
from credit_risk.features import BureauOptions, CleanBureau, build_tree_preprocessor
from credit_risk.split import DataSplit, TrainRoles
from credit_risk.train import (
    BUREAU_AS_RETURNED,
    LIGHTGBM,
    LIGHTGBM_PARAMS,
    LIGHTGBM_WITH_BUREAU,
    features_and_target,
    lightgbm_result,
    predict_pd,
    run_bureau_experiment,
)

TOY_QUERY = """
SELECT SK_ID_CURR, COUNT(*) AS N_CREDITS, SUM(AMT) AS TOTAL
FROM bureau
GROUP BY SK_ID_CURR
"""


@pytest.fixture
def bureau() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.array([3, 1, 3, 3, 9], dtype="int32"),  # 9 is not an applicant
            "SK_ID_BUREAU": np.array([10, 11, 12, 13, 14], dtype="int32"),
            "AMT": [1.0, 2.0, None, 4.0, 5.0],
        }
    )


@pytest.fixture
def application() -> pd.DataFrame:
    return pd.DataFrame(
        {"SK_ID_CURR": np.array([5, 3, 1, 7], dtype="int32"), "AMT_CREDIT": [1.0, 2.0, 3.0, 4.0]},
        index=[10, 20, 30, 40],
    )


class TestReadSql:
    def test_missing_or_comment_only_file_is_none(self, tmp_path: Path) -> None:
        assert read_bureau_sql(tmp_path / "none.sql") is None
        empty = tmp_path / "empty.sql"
        empty.write_text("", encoding="utf-8")
        assert read_bureau_sql(empty) is None
        comments = tmp_path / "comments.sql"
        comments.write_text("-- to do\n/* later\n SELECT 1 */\n  \n", encoding="utf-8")
        assert read_bureau_sql(comments) is None

    def test_query_text_is_returned_unchanged(self, tmp_path: Path) -> None:
        path = tmp_path / "q.sql"
        path.write_text("-- header\n" + TOY_QUERY, encoding="utf-8")
        assert read_bureau_sql(path) == "-- header\n" + TOY_QUERY


class TestRunSql:
    def test_one_row_per_applicant(self, bureau: pd.DataFrame) -> None:
        features = run_bureau_sql(bureau, TOY_QUERY)
        assert sorted(features["SK_ID_CURR"]) == [1, 3, 9]
        assert features["SK_ID_CURR"].is_unique
        assert set(features.columns) == {"SK_ID_CURR", "N_CREDITS", "TOTAL"}

    def test_repeated_applicants_raise(self, bureau: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="repeated"):
            run_bureau_sql(bureau, "SELECT SK_ID_CURR, AMT FROM bureau")

    def test_result_without_the_id_raises(self, bureau: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="SK_ID_CURR"):
            run_bureau_sql(bureau, "SELECT COUNT(*) AS n FROM bureau")

    def test_each_call_gets_a_fresh_connection(self, bureau: pd.DataFrame) -> None:
        run_bureau_sql(bureau, TOY_QUERY)
        smaller = run_bureau_sql(bureau.iloc[:1], TOY_QUERY)
        assert len(smaller) == 1  # not the table registered by the first call


class TestJoin:
    def test_rows_ids_order_and_flag(self, bureau: pd.DataFrame, application: pd.DataFrame) -> None:
        joined = join_bureau_features(application, run_bureau_sql(bureau, TOY_QUERY))
        assert len(joined) == len(application)
        assert joined.index.equals(application.index)
        assert joined["SK_ID_CURR"].tolist() == [5, 3, 1, 7]
        assert joined["SK_ID_CURR"].is_unique
        assert joined["SK_ID_CURR"].dtype == application["SK_ID_CURR"].dtype
        assert joined[HAS_BUREAU].tolist() == [0, 1, 1, 0]
        assert joined[HAS_BUREAU].dtype == "int8"
        # Applicants without records have missing features; id 9 (no application) is dropped.
        assert joined.loc[joined[HAS_BUREAU] == 0, ["N_CREDITS", "TOTAL"]].isna().all().all()
        assert joined.loc[joined[HAS_BUREAU] == 1, "N_CREDITS"].notna().all()
        assert joined["AMT_CREDIT"].tolist() == application["AMT_CREDIT"].tolist()

    def test_no_bureau_records_at_all(
        self, bureau: pd.DataFrame, application: pd.DataFrame
    ) -> None:
        joined = join_bureau_features(application, run_bureau_sql(bureau.iloc[:0], TOY_QUERY))
        assert len(joined) == len(application)
        assert joined[HAS_BUREAU].tolist() == [0, 0, 0, 0]

    def test_column_clash_raises(self, bureau: pd.DataFrame, application: pd.DataFrame) -> None:
        features = run_bureau_sql(
            bureau, "SELECT SK_ID_CURR, SUM(AMT) AS AMT_CREDIT FROM bureau GROUP BY 1"
        )
        with pytest.raises(ValueError, match="AMT_CREDIT"):
            join_bureau_features(application, features)

    def test_repeated_feature_ids_raise(self, application: pd.DataFrame) -> None:
        features = pd.DataFrame({"SK_ID_CURR": [3, 3], "N_CREDITS": [1, 2]})
        with pytest.raises(pd.errors.MergeError):
            join_bureau_features(application, features)


def bureau_frame() -> pd.DataFrame:
    """The four bureau columns and has_bureau for four applicants: no records, a negative debt,
    a missing debt with records, and an ordinary one."""
    return pd.DataFrame(
        {
            "BUREAU_CREDIT_COUNT": [np.nan, 2, 3, 1],
            "BUREAU_ACTIVE_COUNT": [np.nan, 1, 0, 1],
            "BUREAU_MAX_OVERDUE_DAYS": [np.nan, 0, 5, 0],
            "BUREAU_TOTAL_DEBT": [np.nan, -100.0, np.nan, 500.0],
            HAS_BUREAU: np.array([0, 1, 1, 1], dtype="int8"),
        }
    )


class TestCleanBureau:
    def test_as_returned_changes_nothing(self) -> None:
        step = CleanBureau(no_history="nan", negative_debt="keep", missing_debt="nan")
        pd.testing.assert_frame_equal(
            step.fit_transform(bureau_frame()), bureau_frame(), check_dtype=False
        )

    def test_every_option(self) -> None:
        step = CleanBureau(no_history="zero", negative_debt="nan", missing_debt="zero")
        cleaned = step.fit_transform(bureau_frame())
        assert cleaned.loc[0, list(BUREAU_FEATURES)].tolist() == [0.0, 0.0, 0.0, 0.0]
        debt = cleaned["BUREAU_TOTAL_DEBT"]
        assert np.isnan(debt[1])  # negative -> NaN
        assert debt[2] == 0.0  # missing with records -> 0
        assert debt[3] == 500.0
        clipped = CleanBureau(
            no_history="nan", negative_debt="zero", missing_debt="nan"
        ).fit_transform(bureau_frame())
        assert clipped["BUREAU_TOTAL_DEBT"].tolist()[1] == 0.0
        assert np.isnan(clipped["BUREAU_TOTAL_DEBT"][0]) and np.isnan(
            clipped["BUREAU_TOTAL_DEBT"][2]
        )

    def test_input_frame_is_not_changed(self) -> None:
        frame = bureau_frame()
        CleanBureau(no_history="zero", negative_debt="zero", missing_debt="zero").fit_transform(
            frame
        )
        pd.testing.assert_frame_equal(frame, bureau_frame())

    def test_unknown_option_raises(self) -> None:
        with pytest.raises(ValueError, match="negative_debt"):
            BureauOptions(no_history="nan", negative_debt="clip", missing_debt="nan")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="no_history"):
            CleanBureau(no_history="drop", negative_debt="keep", missing_debt="nan").fit(
                bureau_frame()
            )

    def test_step_only_with_options(self) -> None:
        plain = build_tree_preprocessor()
        assert "bureau" not in plain.named_steps
        options = BureauOptions(no_history="zero", negative_debt="keep", missing_debt="nan")
        with_bureau = build_tree_preprocessor(bureau=options)
        assert with_bureau.named_steps["bureau"].get_params() == {
            "no_history": "zero",
            "negative_debt": "keep",
            "missing_debt": "nan",
        }


class TestBureauExperiment:
    QUERY = (
        "SELECT SK_ID_CURR, COUNT(*) AS BUREAU_CREDIT_COUNT, "
        "SUM(CASE WHEN ACTIVE THEN 1 ELSE 0 END) AS BUREAU_ACTIVE_COUNT, "
        "MAX(OVERDUE) AS BUREAU_MAX_OVERDUE_DAYS, SUM(DEBT) AS BUREAU_TOTAL_DEBT "
        "FROM bureau GROUP BY SK_ID_CURR"
    )

    @pytest.fixture
    def setup(self, tmp_path: Path, toy_parts: dict[str, pd.DataFrame]) -> dict[str, object]:
        fit_all, stop, valid = toy_parts["fit"], toy_parts["early_stopping"], toy_parts["valid"]
        fit, calibration = fit_all.iloc[:2500], fit_all.iloc[2500:]
        test = valid.assign(SK_ID_CURR=valid["SK_ID_CURR"] + 100_000)
        application = pd.concat([fit, stop, calibration, valid, test], ignore_index=True)
        rng = np.random.default_rng(0)
        owners = rng.choice(application["SK_ID_CURR"].to_numpy(), size=3000)
        bureau = pd.DataFrame(
            {
                "SK_ID_CURR": owners.astype("int32"),
                "SK_ID_BUREAU": np.arange(len(owners), dtype="int32"),
                "ACTIVE": rng.uniform(size=len(owners)) < 0.5,
                "OVERDUE": rng.integers(0, 30, len(owners)),
                "DEBT": rng.normal(1e5, 5e4, len(owners)),
            }
        )
        paths = DataPaths(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed")
        ParquetStore(paths.processed_dir).save(BUREAU, bureau)
        sql_path = tmp_path / "bureau_features.sql"
        sql_path.write_text(self.QUERY, encoding="utf-8")
        train_ids = (*fit["SK_ID_CURR"], *stop["SK_ID_CURR"], *calibration["SK_ID_CURR"])
        return {
            "paths": paths,
            "application": application,
            "sql_path": sql_path,
            "split": DataSplit(
                train=train_ids, valid=tuple(valid["SK_ID_CURR"]), test=tuple(test["SK_ID_CURR"])
            ),
            "roles": TrainRoles(
                fit=tuple(fit["SK_ID_CURR"]),
                early_stopping=tuple(stop["SK_ID_CURR"]),
                calibration=tuple(calibration["SK_ID_CURR"]),
            ),
            "test_ids": set(test["SK_ID_CURR"]),
            "valid": valid,
        }

    def test_same_settings_as_d14_plus_bureau(self) -> None:
        assert LIGHTGBM_WITH_BUREAU.with_ratios == LIGHTGBM.with_ratios
        assert LIGHTGBM_WITH_BUREAU.bureau == BUREAU_AS_RETURNED

    def test_runs_without_reading_test_records(
        self,
        setup: dict[str, object],
        toy_model: object,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        import credit_risk.train as train

        seen: list[set[int]] = []
        real = train.run_bureau_sql

        def spy(records: pd.DataFrame, sql: str) -> pd.DataFrame:
            seen.append(set(records["SK_ID_CURR"]))
            return real(records, sql)

        monkeypatch.setattr(train, "run_bureau_sql", spy)
        monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)  # the SQL path is shown relative to it
        x_valid, _ = features_and_target(setup["valid"])  # type: ignore[arg-type]
        reference = predict_pd(toy_model, x_valid)  # type: ignore[arg-type]
        entry = run_bureau_experiment(
            setup["paths"],
            setup["application"],
            setup["split"],
            setup["roles"],
            reference,  # type: ignore[arg-type]
            sql_path=setup["sql_path"],
            n_resamples=20,  # type: ignore[arg-type]
        )
        assert entry is not None
        assert seen and not seen[0] & setup["test_ids"]  # type: ignore[operator]
        assert entry["config"]["params"] == dict(LIGHTGBM_PARAMS)
        assert entry["config"]["bureau"] == {
            "no_history": "nan",
            "negative_debt": "keep",
            "missing_debt": "nan",
        }
        assert entry["n_features"] == toy_model.named_steps["model"].n_features_in_ + 5  # type: ignore[attr-defined]
        assert entry["valid"]["n_rows"] == len(setup["valid"])  # type: ignore[arg-type]
        assert 0 < entry["bureau"]["valid"]["share_with_bureau"] < 1
        assert set(entry["paired_bootstrap_vs_lightgbm"]["metrics"]) == {
            "gini",
            "ks",
            "pr_auc",
            "brier",
        }
        assert entry["paired_bootstrap_vs_lightgbm"]["b"] == "lightgbm"

    def test_empty_sql_skips_with_a_message(
        self,
        setup: dict[str, object],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import credit_risk.train as train

        monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
        empty = tmp_path / "empty.sql"
        empty.write_text("-- not written yet", encoding="utf-8")
        entry = run_bureau_experiment(
            setup["paths"],
            setup["application"],
            setup["split"],
            setup["roles"],
            [],  # type: ignore[arg-type]
            sql_path=empty,
        )
        assert entry is None
        assert "skipped" in capsys.readouterr().out

    def test_config_gets_bureau_only_when_used(
        self, toy_model: object, toy_parts: dict[str, pd.DataFrame]
    ) -> None:
        result = lightgbm_result(LIGHTGBM, toy_model, toy_parts["valid"])  # type: ignore[arg-type]
        assert "bureau" not in result["config"]
