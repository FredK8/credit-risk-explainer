"""Print the README's generated blocks from reports/metrics.json (and reports/eval.md if present).

``--readme README.md`` rewrites only the marked blocks of that file (credit_risk.results_table).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from credit_risk.data import PROJECT_ROOT
from credit_risk.evaluate import METRICS_PATH
from credit_risk.faithfulness import EVAL_REPORT_PATH
from credit_risk.results_table import (
    GLANCE_END_MARKER,
    GLANCE_START_MARKER,
    at_a_glance,
    replace_block,
    results_markdown,
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python scripts/make_results_table.py")
    parser.add_argument("--readme", type=Path, help="rewrite the generated blocks of this file")
    args = parser.parse_args(argv)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    eval_md = EVAL_REPORT_PATH.read_text(encoding="utf-8") if EVAL_REPORT_PATH.is_file() else None
    glance = at_a_glance(metrics)
    results = results_markdown(metrics, eval_md)
    if args.readme is None:
        print(glance)
        print(results)
        return
    readme = args.readme if args.readme.is_absolute() else PROJECT_ROOT / args.readme
    text = readme.read_text(encoding="utf-8")
    text = replace_block(text, glance, GLANCE_START_MARKER, GLANCE_END_MARKER)
    readme.write_text(replace_block(text, results), encoding="utf-8")
    print(f"at-a-glance and results blocks -> {readme.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
