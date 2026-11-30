"""Tests for credit_risk.split on small made-up frames (no Kaggle data needed)."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.split import (
    PARTS,
    ROLES,
    TRAIN_ROLES_SPEC,
    DataSplit,
    SplitSpec,
    SplitStore,
    TrainRoles,
    make_split,
    part_summary,
    role_summary,
    select_rows,
    split_train_roles,
)


def toy_frame(n_rows: int = 1000, default_every: int = 10) -> pd.DataFrame:
    """Applicants with made-up ids and every ``default_every``-th one a default."""
    ids = np.arange(1, n_rows + 1, dtype="int32") * 7  # not 0..n-1, so ids are not positions
    target = (np.arange(n_rows) % default_every == 0).astype("int8")
    return pd.DataFrame({"SK_ID_CURR": ids, "TARGET": target})


def defaults_in(frame: pd.DataFrame, ids: tuple[int, ...]) -> int:
    return int(select_rows(frame, ids)["TARGET"].sum())


class TestMakeSplit:
    def test_parts_have_the_d05_sizes_and_default_counts(self) -> None:
        # 1000 applicants with 100 defaults: 70/15/15 gives 700/150/150 rows, 70/15/15 defaults.
        frame = toy_frame()
        split = make_split(frame)
        assert [len(split.ids(part)) for part in PARTS] == [700, 150, 150]
        assert [defaults_in(frame, split.ids(part)) for part in PARTS] == [70, 15, 15]

    def test_parts_are_disjoint_and_cover_every_id(self) -> None:
        frame = toy_frame()
        split = make_split(frame)
        all_ids = [i for part in PARTS for i in split.ids(part)]
        assert sorted(all_ids) == sorted(frame["SK_ID_CURR"].tolist())

    def test_the_same_seed_gives_the_same_split(self) -> None:
        frame = toy_frame()
        assert make_split(frame) == make_split(frame.copy())

    def test_another_seed_gives_another_split(self) -> None:
        frame = toy_frame()
        assert make_split(frame, SplitSpec(seed=42)) != make_split(frame, SplitSpec(seed=7))

    def test_repeated_ids_raise(self) -> None:
        frame = toy_frame()
        frame.loc[1, "SK_ID_CURR"] = frame.loc[0, "SK_ID_CURR"]
        with pytest.raises(ValueError, match="must be unique"):
            make_split(frame)


class TestSplitSpec:
    def test_default_is_d05(self) -> None:
        spec = SplitSpec()
        assert (spec.valid_share, spec.test_share, spec.seed) == (0.15, 0.15, 42)

    @pytest.mark.parametrize(
        ("valid_share", "test_share"),
        [(0.0, 0.15), (0.15, 1.0), (-0.1, 0.15), (0.5, 0.5)],
        ids=["zero", "one", "negative", "nothing-left-for-train"],
    )
    def test_bad_shares_raise(self, valid_share: float, test_share: float) -> None:
        with pytest.raises(ValueError):
            SplitSpec(valid_share=valid_share, test_share=test_share)


class TestDataSplit:
    def test_fields_cannot_be_reassigned(self) -> None:
        split = DataSplit(train=(1, 2), valid=(3,), test=(4,))
        with pytest.raises(FrozenInstanceError):
            split.train = (9,)  # type: ignore[misc]

    def test_stores_sorted_tuples_whatever_it_is_given(self) -> None:
        split = DataSplit(train=[3, 1], valid=np.array([2]), test=(4,))  # type: ignore[arg-type]
        assert split.train == (1, 3)
        assert all(isinstance(split.ids(part), tuple) for part in PARTS)
        assert split == DataSplit(train=(1, 3), valid=(2,), test=(4,))

    def test_overlapping_parts_raise(self) -> None:
        with pytest.raises(ValueError, match="more than one part"):
            DataSplit(train=(1, 2), valid=(2,), test=(4,))

    def test_empty_part_raises(self) -> None:
        with pytest.raises(ValueError, match="test part is empty"):
            DataSplit(train=(1, 2), valid=(3,), test=())

    def test_repeated_id_within_a_part_raises(self) -> None:
        with pytest.raises(ValueError, match="repeated ids"):
            DataSplit(train=(1, 1), valid=(3,), test=(4,))

    def test_unknown_part_name_raises(self) -> None:
        split = DataSplit(train=(1, 2), valid=(3,), test=(4,))
        with pytest.raises(ValueError, match="unknown part"):
            split.ids("holdout")  # type: ignore[arg-type]


class TestSelectRowsAndSummary:
    # Ids 1..10 with defaults at ids 1, 2 and 3; one default in each part.
    FRAME = pd.DataFrame({"SK_ID_CURR": range(1, 11), "TARGET": [1, 1, 1] + [0] * 7})
    SPLIT = DataSplit(train=(1, 4, 5, 6, 7, 8), valid=(2, 9), test=(3, 10))

    def test_select_rows_returns_only_the_given_ids(self) -> None:
        rows = select_rows(self.FRAME, (9, 2))
        assert rows["SK_ID_CURR"].tolist() == [2, 9]  # the frame's order

    def test_select_rows_raises_when_an_id_is_missing(self) -> None:
        with pytest.raises(ValueError, match="does not belong to this frame"):
            select_rows(self.FRAME, (2, 99))

    def test_part_summary_on_the_hand_computed_example(self) -> None:
        summary = part_summary(self.SPLIT, self.FRAME)
        assert summary["train"] == {
            "n_rows": 6,
            "n_defaults": 1,
            "default_rate": pytest.approx(1 / 6),
            "share_of_rows": pytest.approx(0.6),
        }
        for part in ("valid", "test"):
            assert summary[part] == {
                "n_rows": 2,
                "n_defaults": 1,
                "default_rate": 0.5,
                "share_of_rows": pytest.approx(0.2),
            }


class TestSplitStore:
    def test_roundtrip_is_exact(self, tmp_path: Path) -> None:
        split = make_split(toy_frame())
        store = SplitStore(tmp_path / "processed")
        path = store.save(split)
        assert path == store.path and path.name == "split_ids.parquet"
        assert store.load() == split

    def test_file_has_one_row_per_applicant_with_int32_ids(self, tmp_path: Path) -> None:
        store = SplitStore(tmp_path)
        store.save(DataSplit(train=(1, 2), valid=(3,), test=(4,)))
        saved = pd.read_parquet(store.path)
        assert str(saved["SK_ID_CURR"].dtype) == "int32"
        assert saved["part"].tolist() == ["train", "train", "valid", "test"]

    def test_load_rejects_an_unknown_part(self, tmp_path: Path) -> None:
        store = SplitStore(tmp_path)
        pd.DataFrame(
            {"SK_ID_CURR": [1, 2, 3, 4], "part": ["train", "valid", "test", "holdout"]}
        ).to_parquet(store.path, index=False)
        with pytest.raises(ValueError, match="unknown parts"):
            store.load()

    def test_load_rejects_an_id_in_two_parts(self, tmp_path: Path) -> None:
        store = SplitStore(tmp_path)
        pd.DataFrame(
            {"SK_ID_CURR": [1, 2, 3, 2], "part": ["train", "valid", "test", "test"]}
        ).to_parquet(store.path, index=False)
        with pytest.raises(ValueError, match="more than one part"):
            store.load()


class TestTrainRoles:
    def test_spec_is_d11(self) -> None:
        spec = TRAIN_ROLES_SPEC
        assert (spec.valid_share, spec.test_share, spec.seed) == (0.10, 0.10, 42)

    def test_roles_have_the_d11_sizes_and_default_counts(self) -> None:
        # 1000 train applicants with 100 defaults: 80/10/10 gives 800/100/100 rows, 80/10/10 defaults.
        frame = toy_frame()
        roles = split_train_roles(frame)
        assert [len(getattr(roles, role)) for role in ROLES] == [800, 100, 100]
        assert [defaults_in(frame, getattr(roles, role)) for role in ROLES] == [80, 10, 10]

    def test_roles_cover_only_the_given_train_ids(self) -> None:
        frame = toy_frame()
        split = make_split(frame)
        train_rows = select_rows(frame, split.train)
        roles = split_train_roles(train_rows)
        all_ids = sorted(i for role in ROLES for i in getattr(roles, role))
        assert all_ids == list(split.train)
        assert not set(all_ids) & (set(split.valid) | set(split.test))

    def test_the_same_seed_gives_the_same_roles(self) -> None:
        frame = toy_frame()
        assert split_train_roles(frame) == split_train_roles(frame.copy())

    def test_role_summary_on_the_hand_computed_example(self) -> None:
        frame = pd.DataFrame({"SK_ID_CURR": range(1, 11), "TARGET": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]})
        roles = TrainRoles(fit=(1, 3, 4, 5, 6, 7, 8, 9), early_stopping=(2,), calibration=(10,))
        summary = role_summary(roles, frame)
        assert summary["fit"] == {
            "n_rows": 8,
            "n_defaults": 1,
            "default_rate": 0.125,
            "share_of_rows": 0.8,
        }
        assert summary["early_stopping"]["n_defaults"] == 1
        assert summary["calibration"]["default_rate"] == 0.0

    def test_frozen_and_validated_like_data_split(self) -> None:
        roles = TrainRoles(fit=[3, 1], early_stopping=(2,), calibration=(4,))  # type: ignore[arg-type]
        assert roles.fit == (1, 3)
        with pytest.raises(FrozenInstanceError):
            roles.fit = (9,)  # type: ignore[misc]
        with pytest.raises(ValueError, match="more than one part"):
            TrainRoles(fit=(1, 2), early_stopping=(2,), calibration=(4,))
        with pytest.raises(ValueError, match="calibration part is empty"):
            TrainRoles(fit=(1, 2), early_stopping=(3,), calibration=())
