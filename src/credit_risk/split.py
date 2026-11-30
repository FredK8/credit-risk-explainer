"""Train/validation/test split of application_train (D-05): stratified 70/15/15 by TARGET, seed 42.

The split is saved as lists of SK_ID_CURR, so every later stage uses exactly the same rows,
even if a future scikit-learn shuffles differently. Train fits models, valid is used for every
choice, and test is not used before Stage 8.

Usage: ``uv run python -m credit_risk.split`` writes ``data/processed/split_ids.parquet`` and
the row and default counts per part to ``reports/metrics.json``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.data import (
    APPLICATION_TRAIN,
    ID_COLUMN,
    PROJECT_ROOT,
    TARGET_COLUMN,
    DataPaths,
    ParquetStore,
)
from credit_risk.evaluate import METRICS_PATH, update_metrics_json

Part = Literal["train", "valid", "test"]
PARTS: tuple[Part, ...] = ("train", "valid", "test")


@dataclass(frozen=True)
class SplitSpec:
    """Shares of the validation and test parts and the seed; train gets the rest."""

    valid_share: float = 0.15
    test_share: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        for name, share in (("valid_share", self.valid_share), ("test_share", self.test_share)):
            if not 0 < share < 1:
                raise ValueError(f"{name} must lie strictly between 0 and 1, got {share}")
        if self.valid_share + self.test_share >= 1:
            raise ValueError("valid_share + test_share must be below 1, so that train is not empty")


@dataclass(frozen=True)
class DataSplit:
    """Applicant ids of the three parts.

    Each part is stored as a sorted tuple of Python ints. A tuple of ints is immutable all the
    way down (unlike a list, or a numpy array whose write flag can be switched back on), and
    sorting makes two splits with the same ids equal however the ids were ordered.
    """

    train: tuple[int, ...]
    valid: tuple[int, ...]
    test: tuple[int, ...]

    def __post_init__(self) -> None:
        for part in PARTS:
            ids = tuple(sorted(int(i) for i in getattr(self, part)))
            if not ids:
                raise ValueError(f"the {part} part is empty")
            if len(set(ids)) != len(ids):
                raise ValueError(f"the {part} part has repeated ids")
            # object.__setattr__ is the documented way to set a field of a frozen dataclass
            # during initialisation.
            object.__setattr__(self, part, ids)
        n_total = sum(len(getattr(self, part)) for part in PARTS)
        if len(set().union(*(getattr(self, part) for part in PARTS))) != n_total:
            raise ValueError("an applicant id appears in more than one part")

    def ids(self, part: Part) -> tuple[int, ...]:
        """The ids of one part, by name."""
        if part not in PARTS:
            raise ValueError(f"unknown part {part!r}; expected one of {PARTS}")
        ids: tuple[int, ...] = getattr(self, part)
        return ids


def make_split(frame: pd.DataFrame, spec: SplitSpec = SplitSpec()) -> DataSplit:
    """Split the applicants in ``frame`` (columns SK_ID_CURR and TARGET), stratified by TARGET.

    Two stratified steps: first the holdout (valid + test) is cut off from train, then the
    holdout is split into valid and test. Both steps keep the default rate of their input, so
    all three parts end up with the same default rate.
    """
    ids = frame[ID_COLUMN].to_numpy()
    target = frame[TARGET_COLUMN].to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{ID_COLUMN} must be unique to split by applicant")
    holdout_share = spec.valid_share + spec.test_share
    train_ids, holdout_ids, _, holdout_target = train_test_split(
        ids, target, test_size=holdout_share, stratify=target, random_state=spec.seed
    )
    valid_ids, test_ids = train_test_split(
        holdout_ids,
        test_size=spec.test_share / holdout_share,
        stratify=holdout_target,
        random_state=spec.seed,
    )
    return DataSplit(
        train=tuple(train_ids.tolist()),
        valid=tuple(valid_ids.tolist()),
        test=tuple(test_ids.tolist()),
    )


def select_rows(frame: pd.DataFrame, ids: Iterable[int]) -> pd.DataFrame:
    """Rows of ``frame`` whose SK_ID_CURR is in ``ids``, in the frame's order.

    Raises if some ids are not in the frame, which would mean the split and the data disagree.
    """
    wanted = list(ids)
    rows = frame.loc[frame[ID_COLUMN].isin(wanted)]
    if len(rows) != len(wanted):
        raise ValueError(
            f"{len(wanted):,} ids were requested but {len(rows):,} rows match: "
            "the split does not belong to this frame"
        )
    return rows


def part_summary(split: DataSplit, frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Rows, defaults, default rate and share of all rows for each part, JSON-ready."""
    n_total = sum(len(split.ids(part)) for part in PARTS)
    summary: dict[str, dict[str, float | int]] = {}
    for part in PARTS:
        target = select_rows(frame, split.ids(part))[TARGET_COLUMN]
        summary[part] = {
            "n_rows": len(target),
            "n_defaults": int(target.sum()),
            "default_rate": float(target.mean()),
            "share_of_rows": len(target) / n_total,
        }
    return summary


class SplitStore:
    """Saves and loads a DataSplit as one parquet file in a directory.

    The file is in long format, one row per applicant: SK_ID_CURR (int32) and part
    ("train", "valid" or "test").
    """

    def __init__(self, processed_dir: Path) -> None:
        self._path = processed_dir / "split_ids.parquet"

    @property
    def path(self) -> Path:
        """Location of the split file."""
        return self._path

    def save(self, split: DataSplit) -> Path:
        """Write ``split`` and return the file path."""
        frame = pd.DataFrame(
            {
                ID_COLUMN: np.concatenate([split.ids(part) for part in PARTS]).astype("int32"),
                "part": np.repeat(PARTS, [len(split.ids(part)) for part in PARTS]),
            }
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(self._path, index=False)
        return self._path

    def load(self) -> DataSplit:
        """Read the split; DataSplit then checks that the parts are non-empty and disjoint."""
        frame = pd.read_parquet(self._path)
        unknown = sorted(set(frame["part"].unique()) - set(PARTS))
        if unknown:
            raise ValueError(f"{self._path.name} has unknown parts: {unknown}")
        return DataSplit(
            **{
                part: tuple(frame.loc[frame["part"] == part, ID_COLUMN].tolist())
                for part in PARTS
            }
        )


def main() -> None:
    """Make the D-05 split, save it, and report rows and defaults per part (aggregates only)."""
    paths = DataPaths.default()
    frame = ParquetStore(paths.processed_dir).load(APPLICATION_TRAIN)[[ID_COLUMN, TARGET_COLUMN]]
    spec = SplitSpec()
    split = make_split(frame, spec)
    saved = SplitStore(paths.processed_dir).save(split)
    summary = part_summary(split, frame)
    update_metrics_json(
        METRICS_PATH,
        {"split": {"spec": {**asdict(spec), "stratify": TARGET_COLUMN, "decision": "D-05"}, **summary}},
    )
    for part, counts in summary.items():
        print(
            f"{part:>5}: {counts['n_rows']:>7,} rows, {counts['n_defaults']:>6,} defaults "
            f"({counts['default_rate']:.2%}), {counts['share_of_rows']:.1%} of all rows"
        )
    print(f"split ids -> {saved.relative_to(PROJECT_ROOT)}")
    print(f"counts    -> {METRICS_PATH.relative_to(PROJECT_ROOT)} ['split']")


if __name__ == "__main__":
    main()
