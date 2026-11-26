# AI log

One line per stage: date · stage · what was done.

- 2026-11-27 · Stage 0 · Project skeleton: package moved to src/credit_risk (uv_build module-name); dependencies added with uv (pytest and jupyter in the dev group); data.py (DataPaths, TableSpec, CsvTableReader, ParquetStore, copy_raw_to_parquet) writes exact parquet copies with int32 ids and int8 TARGET; tests/test_data.py has 20 tests (17 synthetic, 3 on real data that skip without data/raw); DECISIONS.md template, README stub; OOP rule added to CLAUDE.md and copied to AGENTS.md.
