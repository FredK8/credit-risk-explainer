"""Shared fixtures: synthetic applicants and a small LightGBM fitted on them (no Kaggle data).

The model goes through the real ``train.fit_lightgbm``, so explain, tools, llm and mcp_server
are tested on the same code path as the D-14 model. It is fitted once per test run.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from credit_risk.explain import FeatureNames, ShapExplainer
from credit_risk.train import LIGHTGBM, features_and_target, fit_lightgbm


def synthetic_applications(n_rows: int, seed: int, first_id: int) -> pd.DataFrame:
    """Made-up applicants whose risk depends on several features, with gaps and placeholders."""
    rng = np.random.default_rng(seed)
    ext = rng.uniform(0, 1, n_rows)
    age = -rng.integers(7_000, 25_000, n_rows)
    income = rng.uniform(1e5, 3e5, n_rows)
    credit = rng.uniform(2e5, 9e5, n_rows)
    annuity = credit / rng.uniform(10, 30, n_rows)
    placeholder = rng.uniform(size=n_rows) < 0.2
    occupation = rng.choice(
        np.array(["Laborers", "Drivers", "Managers", None], dtype=object), n_rows
    )
    log_odds = (
        -2.0
        - 3.0 * (ext - 0.5)
        + 0.4 * (credit / income - 3.0)
        + 0.6 * (occupation == "Laborers")
        - 0.5 * placeholder
        + (age + 16_000) / 8_000
    )
    target = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(first_id, first_id + n_rows),
            "TARGET": target.astype("int8"),
            "CODE_GENDER": pd.array(rng.choice(["M", "F"], n_rows), dtype="str"),
            "EXT_SOURCE_3": np.where(rng.uniform(size=n_rows) < 0.2, np.nan, ext),
            "DAYS_BIRTH": age,
            "DAYS_EMPLOYED": np.where(placeholder, 365243, -rng.integers(100, 10_000, n_rows)),
            "AMT_INCOME_TOTAL": income,
            "AMT_CREDIT": credit,
            "AMT_ANNUITY": annuity,
            "OCCUPATION_TYPE": pd.array(occupation, dtype="str"),
            "ORGANIZATION_TYPE": pd.array(
                rng.choice(["Trade: type 7", "Business Entity Type 3", "XNA"], n_rows), dtype="str"
            ),
        }
    )


@pytest.fixture(scope="session")
def toy_parts() -> dict[str, pd.DataFrame]:
    return {
        "fit": synthetic_applications(3000, seed=21, first_id=1),
        "early_stopping": synthetic_applications(800, seed=22, first_id=10_000),
        "valid": synthetic_applications(300, seed=23, first_id=20_000),
    }


@pytest.fixture(scope="session")
def toy_model(toy_parts: dict[str, pd.DataFrame]) -> Pipeline:
    return fit_lightgbm(LIGHTGBM, toy_parts["fit"], toy_parts["early_stopping"])


@pytest.fixture(scope="session")
def toy_applicants(toy_parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    features, _ = features_and_target(toy_parts["valid"])
    return features


@pytest.fixture(scope="session")
def toy_explainer(toy_model: Pipeline) -> ShapExplainer:
    names = FeatureNames({"EXT_SOURCE_3": "Normalized score from external data source"})
    return ShapExplainer(toy_model, names)
