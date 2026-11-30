"""Tests for credit_risk.features on a tiny made-up frame with answers known by hand."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline

from credit_risk.features import (
    AFFORDABILITY_RATIOS,
    DESCRIPTION_NOTES,
    ENGINEERED_DESCRIPTIONS,
    MISSING_CATEGORY,
    NON_FEATURE_COLUMNS,
    PLACEHOLDER_FLAG,
    PROTECTED_COLUMNS,
    AddRatios,
    AsCategory,
    DropColumns,
    PlaceholderToNaN,
    Ratio,
    build_preprocessor,
    build_tree_preprocessor,
    count_missing_indicators,
    model_feature_names,
)

PLACEHOLDER = 365243


def toy_train() -> pd.DataFrame:
    """Six made-up applicants. Hand-computed facts used below:

    - DAYS_EMPLOYED without the two placeholders: -1000, -2000, -500, -3000 -> median -1500.
    - EXT_SOURCE_3 without NaN: 0.5, 0.7, 0.2, 0.6 -> median 0.55.
    - CREDIT_TO_INCOME: 3.0, 2.0, 2.5, 2.0, 2.0, 1.5; ANNUITY_TO_INCOME: 0.15, NaN, 0.2, 0.1, 0.1, 0.1.
    """
    return pd.DataFrame(
        {
            "SK_ID_CURR": [11, 12, 13, 14, 15, 16],
            "TARGET": [0, 1, 0, 0, 1, 0],
            "CODE_GENDER": pd.array(["M", "F", "F", "M", "XNA", "F"], dtype="str"),
            "NAME_FAMILY_STATUS": pd.array(
                ["Married", "Single / not married", "Married", "Widow", "Civil marriage", "Separated"],
                dtype="str",
            ),
            "CNT_FAM_MEMBERS": [2.0, 1.0, 3.0, 1.0, 2.0, np.nan],
            "CNT_CHILDREN": [0, 0, 1, 0, 0, 0],
            "DAYS_BIRTH": [-10000, -12000, -20000, -15000, -22000, -9000],
            "DAYS_EMPLOYED": [-1000, PLACEHOLDER, -2000, -500, PLACEHOLDER, -3000],
            "AMT_INCOME_TOTAL": [100.0, 200.0, 100.0, 400.0, 50.0, 100.0],
            "AMT_CREDIT": [300.0, 400.0, 250.0, 800.0, 100.0, 150.0],
            "AMT_ANNUITY": [15.0, np.nan, 20.0, 40.0, 5.0, 10.0],
            "EXT_SOURCE_3": [0.5, np.nan, 0.7, 0.2, np.nan, 0.6],
            "OCCUPATION_TYPE": pd.array(
                ["Laborers", None, "Drivers", "Laborers", None, "Drivers"], dtype="str"
            ),
        }
    )


def toy_valid() -> pd.DataFrame:
    """Two applicants with values far from train and an occupation train has never seen."""
    frame = toy_train().iloc[:2].copy()
    frame["SK_ID_CURR"] = [21, 22]
    frame["DAYS_EMPLOYED"] = [-90000, -80000]
    frame["EXT_SOURCE_3"] = [np.nan, np.nan]
    frame["OCCUPATION_TYPE"] = pd.array(["Pilots", "Pilots"], dtype="str")
    return frame


def transformed(preprocessor: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(preprocessor.transform(frame), columns=model_feature_names(preprocessor))


def fitted_step(preprocessor: Pipeline, branch: str, step: str) -> object:
    return preprocessor.named_steps["encode"].named_transformers_[branch].named_steps[step]


class TestExcludedColumns:
    def test_excluded_columns_never_reach_the_model(self) -> None:
        names = model_feature_names(build_preprocessor().fit(toy_train()))
        for column in PROTECTED_COLUMNS + NON_FEATURE_COLUMNS:
            assert not [name for name in names if column in name], column
        # D-08 keeps age and the number of children.
        assert {"numeric__DAYS_BIRTH", "numeric__CNT_CHILDREN"} <= set(names)

    def test_output_does_not_depend_on_excluded_columns(self) -> None:
        train = toy_train()
        changed = train.assign(
            SK_ID_CURR=train["SK_ID_CURR"] + 1000,
            TARGET=1 - train["TARGET"],
            CODE_GENDER=pd.array(["F", "M", "M", "F", "F", "M"], dtype="str"),
            NAME_FAMILY_STATUS=pd.array(["Widow"] * 6, dtype="str"),
            CNT_FAM_MEMBERS=9.0,
        )
        # Fitted on either frame, and applied to either frame, the output is the same.
        np.testing.assert_array_equal(
            build_preprocessor().fit_transform(train), build_preprocessor().fit_transform(changed)
        )
        fitted = build_preprocessor().fit(train)
        np.testing.assert_array_equal(fitted.transform(train), fitted.transform(changed))

    def test_drop_columns_ignores_absent_columns(self) -> None:
        frame = toy_train().drop(columns=["CODE_GENDER", "TARGET"])
        result = DropColumns(("CODE_GENDER", "TARGET", "NAME_FAMILY_STATUS")).fit_transform(frame)
        assert "NAME_FAMILY_STATUS" not in result.columns
        assert len(result.columns) == len(frame.columns) - 1


class TestPlaceholderToNaN:
    def test_placeholder_becomes_nan_with_the_flag_set(self) -> None:
        frame = toy_train()
        before = frame.copy()
        result = PlaceholderToNaN().fit_transform(frame)
        assert result[PLACEHOLDER_FLAG].tolist() == [0, 1, 0, 0, 1, 0]
        assert str(result[PLACEHOLDER_FLAG].dtype) == "int8"
        assert result["DAYS_EMPLOYED"].isna().tolist() == [False, True, False, False, True, False]
        assert result["DAYS_EMPLOYED"].dropna().tolist() == [-1000, -2000, -500, -3000]
        pd.testing.assert_frame_equal(frame, before)  # the input is not changed

    def test_existing_nan_stays_nan_without_the_flag(self) -> None:
        frame = pd.DataFrame({"DAYS_EMPLOYED": [np.nan, -10.0]})
        result = PlaceholderToNaN().fit_transform(frame)
        assert result["DAYS_EMPLOYED"].isna().tolist() == [True, False]
        assert result[PLACEHOLDER_FLAG].tolist() == [0, 0]

    def test_missing_column_raises(self) -> None:
        with pytest.raises(ValueError, match="needs the columns"):
            PlaceholderToNaN().fit(pd.DataFrame({"OTHER": [1]}))


class TestAddRatios:
    def test_ratios_on_the_hand_computed_example(self) -> None:
        result = AddRatios().fit_transform(toy_train())
        assert result["CREDIT_TO_INCOME"].tolist() == [3.0, 2.0, 2.5, 2.0, 2.0, 1.5]
        expected_annuity = [0.15, np.nan, 0.2, 0.1, 0.1, 0.1]
        np.testing.assert_allclose(result["ANNUITY_TO_INCOME"], expected_annuity)
        assert {"AMT_CREDIT", "AMT_ANNUITY", "AMT_INCOME_TOTAL"} <= set(result.columns)

    def test_zero_denominator_gives_nan_not_inf(self) -> None:
        frame = pd.DataFrame({"A": [1.0, 2.0], "B": [0.0, 4.0]})
        result = AddRatios((Ratio("A_TO_B", "A", "B"),)).fit_transform(frame)
        assert result["A_TO_B"].isna().tolist() == [True, False]
        assert result["A_TO_B"].iloc[1] == 0.5

    def test_preprocessor_without_ratios_has_no_ratio_columns(self) -> None:
        ratio_names = {ratio.name for ratio in AFFORDABILITY_RATIOS}
        with_ratios = model_feature_names(build_preprocessor().fit(toy_train()))
        without = model_feature_names(build_preprocessor(with_ratios=False).fit(toy_train()))
        assert {f"numeric__{name}" for name in ratio_names} <= set(with_ratios)
        assert not [name for name in without if any(ratio in name for ratio in ratio_names)]


class TestMissingValues:
    def test_missing_category_and_indicators_follow_d07(self) -> None:
        names = model_feature_names(build_preprocessor().fit(toy_train()))
        assert "categorical__OCCUPATION_TYPE_MISSING" in names
        indicators = {name for name in names if "__missingindicator_" in name}
        # Numeric columns with NaN in train. DAYS_EMPLOYED has NaN after D-02 but keeps only
        # the flag, and CNT_FAM_MEMBERS is dropped before imputation.
        assert indicators == {
            "numeric__missingindicator_AMT_ANNUITY",
            "numeric__missingindicator_ANNUITY_TO_INCOME",
            "numeric__missingindicator_EXT_SOURCE_3",
        }
        assert count_missing_indicators(names) == 3
        assert {"days_employed__DAYS_EMPLOYED", f"numeric__{PLACEHOLDER_FLAG}"} <= set(names)


class TestFittedOnTrainOnly:
    def test_imputer_and_scaler_learn_from_train(self) -> None:
        preprocessor = build_preprocessor().fit(toy_train())
        days_imputer = fitted_step(preprocessor, "days_employed", "impute")
        days_scaler = fitted_step(preprocessor, "days_employed", "scale")
        numeric_imputer = fitted_step(preprocessor, "numeric", "impute")
        medians = dict(zip(numeric_imputer.feature_names_in_, numeric_imputer.statistics_))
        assert days_imputer.statistics_.tolist() == [-1500.0]
        # After imputation: -1000, -1500, -2000, -500, -1500, -3000 -> mean -9500 / 6.
        assert days_scaler.mean_[0] == pytest.approx(-9500 / 6)
        assert medians["EXT_SOURCE_3"] == pytest.approx(0.55)

    def test_transforming_valid_uses_train_statistics_and_changes_nothing(self) -> None:
        preprocessor = build_preprocessor().fit(toy_train())
        days_scaler = fitted_step(preprocessor, "days_employed", "scale")
        numeric_imputer = fitted_step(preprocessor, "numeric", "impute")
        mean_before, medians_before = days_scaler.mean_.copy(), numeric_imputer.statistics_.copy()

        result = transformed(preprocessor, toy_valid())

        np.testing.assert_array_equal(days_scaler.mean_, mean_before)
        np.testing.assert_array_equal(numeric_imputer.statistics_, medians_before)
        expected = (np.array([-90000, -80000]) - days_scaler.mean_[0]) / days_scaler.scale_[0]
        np.testing.assert_allclose(result["days_employed__DAYS_EMPLOYED"], expected)
        # The unseen occupation "Pilots" becomes all zeros in the occupation block.
        occupation = [name for name in result.columns if "OCCUPATION_TYPE" in name]
        assert occupation and (result[occupation] == 0).all().all()


class TestSklearnContract:
    def test_preprocessor_can_be_cloned(self) -> None:
        preprocessor = build_preprocessor()
        twin = clone(preprocessor)
        assert twin.get_params(deep=False)["steps"][0][0] == "drop"
        np.testing.assert_array_equal(
            preprocessor.fit_transform(toy_train()), twin.fit_transform(toy_train())
        )

    def test_custom_steps_reject_a_bare_array(self) -> None:
        with pytest.raises(TypeError, match="needs a pandas DataFrame"):
            DropColumns(("A",)).fit(np.zeros((2, 2)))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="needs a pandas DataFrame"):
            AsCategory().fit(np.zeros((2, 2)))  # type: ignore[arg-type]


class TestAsCategory:
    def test_categories_are_learned_in_fit_with_missing_added(self) -> None:
        step = AsCategory().fit(toy_train())
        # Only the non-numeric columns; values sorted, MISSING added.
        assert step.categories_ == {
            "CODE_GENDER": ("F", "M", MISSING_CATEGORY, "XNA"),
            "NAME_FAMILY_STATUS": (
                "Civil marriage",
                MISSING_CATEGORY,
                "Married",
                "Separated",
                "Single / not married",
                "Widow",
            ),
            "OCCUPATION_TYPE": ("Drivers", "Laborers", MISSING_CATEGORY),
        }

    def test_nan_becomes_missing_and_numerics_are_untouched(self) -> None:
        frame = toy_train()
        before = frame.copy()
        result = AsCategory().fit_transform(frame)
        occupation = result["OCCUPATION_TYPE"]
        assert isinstance(occupation.dtype, pd.CategoricalDtype)
        assert occupation.tolist() == [
            "Laborers",
            MISSING_CATEGORY,
            "Drivers",
            "Laborers",
            MISSING_CATEGORY,
            "Drivers",
        ]
        numeric = frame.select_dtypes(include="number").columns
        pd.testing.assert_frame_equal(result[numeric], frame[numeric])  # NaN stays NaN
        pd.testing.assert_frame_equal(frame, before)  # the input is not changed

    def test_unseen_category_becomes_nan_and_codes_match_train(self) -> None:
        step = AsCategory().fit(toy_train())
        valid = toy_valid().assign(
            OCCUPATION_TYPE=pd.array(["Pilots", "Drivers"], dtype="str")
        )
        occupation = step.transform(valid)["OCCUPATION_TYPE"]
        assert occupation.isna().tolist() == [True, False]
        # Same category list, so "Drivers" has the same code as in train.
        assert list(occupation.cat.categories) == ["Drivers", "Laborers", MISSING_CATEGORY]
        assert occupation.cat.codes.tolist() == [-1, 0]

    def test_values_with_spaces_colons_and_commas_are_kept_as_they_are(self) -> None:
        frame = pd.DataFrame(
            {"ORGANIZATION_TYPE": pd.array(["Trade: type 7", "Spouse, partner", None], dtype="str")}
        )
        result = AsCategory().fit_transform(frame)["ORGANIZATION_TYPE"]
        assert result.tolist() == ["Trade: type 7", "Spouse, partner", MISSING_CATEGORY]

    def test_transform_before_fit_raises(self) -> None:
        with pytest.raises(NotFittedError):
            AsCategory().transform(toy_train())


class TestTreePreprocessor:
    def test_raw_names_native_nan_no_indicators(self) -> None:
        result = build_tree_preprocessor().fit_transform(toy_train())
        for column in PROTECTED_COLUMNS + NON_FEATURE_COLUMNS:
            assert column not in result.columns
        assert {PLACEHOLDER_FLAG, "CREDIT_TO_INCOME", "ANNUITY_TO_INCOME"} <= set(result.columns)
        assert not [name for name in result.columns if "__" in name]  # no encoder prefixes
        # D-13: numeric NaN is kept, not imputed.
        assert result["EXT_SOURCE_3"].isna().tolist() == [False, True, False, False, True, False]
        assert result["DAYS_EMPLOYED"].isna().sum() == 2
        assert isinstance(result["OCCUPATION_TYPE"].dtype, pd.CategoricalDtype)

    def test_without_ratios(self) -> None:
        result = build_tree_preprocessor(with_ratios=False).fit_transform(toy_train())
        assert not {ratio.name for ratio in AFFORDABILITY_RATIOS} & set(result.columns)

    def test_can_be_cloned(self) -> None:
        twin = clone(build_tree_preprocessor())
        pd.testing.assert_frame_equal(
            twin.fit_transform(toy_train()), build_tree_preprocessor().fit_transform(toy_train())
        )


class TestDescriptions:
    def test_every_column_the_tree_preprocessor_creates_has_a_description(self) -> None:
        train = toy_train()
        created = set(build_tree_preprocessor().fit_transform(train).columns) - set(train.columns)
        assert created == {"CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", PLACEHOLDER_FLAG}
        assert created <= set(ENGINEERED_DESCRIPTIONS)
        assert all(ENGINEERED_DESCRIPTIONS[column].strip() for column in created)

    def test_notes_name_raw_columns_the_pipeline_changes(self) -> None:
        # DAYS_EMPLOYED keeps its raw name but loses the placeholder (D-02), so its Kaggle
        # description gets a note rather than a replacement.
        assert set(DESCRIPTION_NOTES) == {"DAYS_EMPLOYED"}
        assert "D-02" in DESCRIPTION_NOTES["DAYS_EMPLOYED"]

    def test_descriptions_are_read_only(self) -> None:
        with pytest.raises(TypeError):
            ENGINEERED_DESCRIPTIONS["X"] = "y"  # type: ignore[index]
