"""Redraw Fig. 3 (a)-(c) from saved CSV data (no simulation).

Reads `exp1_traces.csv` and `exp1_meta.json` written by `run.py`.

    PYTHONPATH=src python experiments/exp1_bayesian_like/plot.py \\
        --input-dir outputs/exp1 --output-dir outputs/exp1
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import argparse
import json
import sys

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.table_io import read_table  # noqa: E402
from experiments.exp1_bayesian_like.plotting import save_paper_figures  # noqa: E402
from experiments.exp1_bayesian_like.run import logs_from_table  # noqa: E402


def plot_from_directory(input_dir: str | Path, output_dir: str | Path) -> list[Path]:
    input_dir = Path(input_dir)
    meta = json.loads((input_dir / "exp1_meta.json").read_text())
    table = read_table(input_dir / "exp1_traces.csv")
    logs = logs_from_table(table, probabilities=meta["probabilities"], forced_steps=meta["forced_steps"])
    return save_paper_figures(logs, output_dir)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw Fig. 3 (a)-(c) from CSV data.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in plot_from_directory(args.input_dir, args.output_dir):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
