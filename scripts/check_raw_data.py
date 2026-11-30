"""Check that the Home Credit copy in data/raw matches the original Kaggle files.

Prints only shapes, rates and column checks, never raw rows.
Run from the repo root:  uv run --with pandas python scripts/check_raw_data.py
"""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw")

# Expected values for the original competition files (approximate, from public EDAs).
EXPECTED_APP_ROWS = 307_511
EXPECTED_APP_COLS = 122
EXPECTED_BUREAU_ROWS = 1_716_428
EXPECTED_BUREAU_COLS = 17
EXPECTED_TARGET_RATE = 0.0807

REQUIRED_APP_COLS = ["SK_ID_CURR", "TARGET", "CODE_GENDER", "DAYS_BIRTH", "DAYS_EMPLOYED"]
REQUIRED_BUREAU_COLS = [
    "SK_ID_CURR",
    "SK_ID_BUREAU",
    "CREDIT_ACTIVE",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_SUM_DEBT",
]


def status(ok: bool) -> str:
    return "OK  " if ok else "FAIL"


def close(actual: float, expected: float, rel_tol: float) -> bool:
    return abs(actual - expected) <= rel_tol * expected


def main() -> None:
    results: list[bool] = []

    files = {
        "application": RAW / "application_train.csv",
        "bureau": RAW / "bureau.csv",
        "description": RAW / "HomeCredit_columns_description.csv",
    }
    for path in files.values():
        ok = path.exists()
        results.append(ok)
        size = f"{path.stat().st_size / 1e6:.1f} MB" if ok else "missing"
        print(f"[{status(ok)}] file {path} ({size})")
    if not all(results):
        print("\nSome files are missing. Check names and the data/raw folder.")
        return

    app = pd.read_csv(files["application"])
    print("\n--- application_train ---")
    checks = [
        (
            "rows",
            close(len(app), EXPECTED_APP_ROWS, 0.001),
            f"{len(app):,} (expected ~{EXPECTED_APP_ROWS:,})",
        ),
        (
            "columns",
            app.shape[1] == EXPECTED_APP_COLS,
            f"{app.shape[1]} (expected {EXPECTED_APP_COLS})",
        ),
        ("no index column added", not any(c.startswith("Unnamed") for c in app.columns), ""),
        (
            "required columns",
            all(c in app.columns for c in REQUIRED_APP_COLS),
            ", ".join(REQUIRED_APP_COLS),
        ),
        ("SK_ID_CURR unique", app["SK_ID_CURR"].is_unique if "SK_ID_CURR" in app else False, ""),
    ]
    if "TARGET" in app:
        rate = app["TARGET"].mean()
        checks.append(
            (
                "TARGET rate",
                close(rate, EXPECTED_TARGET_RATE, 0.02),
                f"{rate:.4f} (expected ~{EXPECTED_TARGET_RATE})",
            )
        )
    ext = sorted(c for c in app.columns if c.startswith("EXT_SOURCE"))
    checks.append(
        (
            "EXT_SOURCE only 1-3",
            ext == ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"],
            ", ".join(ext),
        )
    )
    for label, ok, detail in checks:
        results.append(ok)
        print(f"[{status(ok)}] {label} {detail}".rstrip())

    bureau = pd.read_csv(files["bureau"])
    print("\n--- bureau ---")
    b_checks = [
        (
            "rows",
            close(len(bureau), EXPECTED_BUREAU_ROWS, 0.001),
            f"{len(bureau):,} (expected ~{EXPECTED_BUREAU_ROWS:,})",
        ),
        (
            "columns",
            bureau.shape[1] == EXPECTED_BUREAU_COLS,
            f"{bureau.shape[1]} (expected {EXPECTED_BUREAU_COLS})",
        ),
        (
            "required columns",
            all(c in bureau.columns for c in REQUIRED_BUREAU_COLS),
            ", ".join(REQUIRED_BUREAU_COLS),
        ),
    ]
    for label, ok, detail in b_checks:
        results.append(ok)
        print(f"[{status(ok)}] {label} {detail}".rstrip())
    if "SK_ID_CURR" in bureau and "SK_ID_CURR" in app:
        share = app["SK_ID_CURR"].isin(bureau["SK_ID_CURR"]).mean()
        print(f"[info] share of applicants with any bureau record: {share:.1%}")

    print("\n--- columns description ---")
    desc = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            desc = pd.read_csv(files["description"], encoding=enc)
            print(f"[OK  ] read with encoding {enc}, {len(desc)} rows")
            break
        except UnicodeDecodeError:
            continue
    if desc is not None and {"Table", "Row"} <= set(desc.columns):
        described = set(desc.loc[desc["Table"].str.contains("application", case=False), "Row"])
        missing = sorted(set(app.columns) - described - {"SK_ID_CURR", "TARGET"})
        extra = (
            f"not described: {', '.join(missing[:10])}"
            if missing
            else "all application columns are described"
        )
        print(f"[info] {extra}")
    else:
        results.append(False)
        print("[FAIL] could not read the description file or it has unexpected columns")

    verdict = "copy matches the original" if all(results) else "something differs: see FAIL lines"
    print("\nRESULT:", verdict)


if __name__ == "__main__":
    main()
