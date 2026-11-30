"""Print the README's result tables from reports/metrics.json (and reports/eval.md if present).

``--readme README.md`` also rewrites the block between the results markers in that file; the
rest of the README is left as it is. The tables are built by credit_risk.results_table.

Usage: ``uv run python scripts/make_results_table.py [--readme README.md]``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from credit_risk.data import PROJECT_ROOT
from credit_risk.evaluate import METRICS_PATH
from credit_risk.faithfulness import EVAL_REPORT_PATH
from credit_risk.results_table import replace_block, results_markdown


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python scripts/make_results_table.py")
    parser.add_argument("--readme", type=Path, help="rewrite the results block of this file")
    args = parser.parse_args(argv)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    eval_md = EVAL_REPORT_PATH.read_text(encoding="utf-8") if EVAL_REPORT_PATH.is_file() else None
    block = results_markdown(metrics, eval_md)
    if args.readme is None:
        print(block)
        return
    readme = args.readme if args.readme.is_absolute() else PROJECT_ROOT / args.readme
    readme.write_text(replace_block(readme.read_text(encoding="utf-8"), block), encoding="utf-8")
    print(f"results block -> {readme.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
