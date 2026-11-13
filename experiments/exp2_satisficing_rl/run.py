"""Entry point for Experiment 2 (paper Sec. 6).

Compares RS with a fixed satisfaction level, RS with the dynamic
satisfaction-level strategy, SAT-UCB+, Softsatisficing, and TS on 8-armed
Bernoulli bandits whose reward probabilities are drawn from `Uniform(0, 1)`.
Two satisfaction cases are evaluated: `S_opt` and `S = 1.0`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Sequence
import argparse
import json
import sys

import numpy as np

if __package__ is None or __package__ == "":
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "src"))

from rs_acb.bandit import sample_bandit_probabilities  # noqa: E402
from rs_acb.metrics import optimal_satisfaction_level  # noqa: E402
from rs_acb.results import BatchResult  # noqa: E402
from rs_acb.runner import run_many  # noqa: E402
from experiments.exp2_satisficing_rl.methods import (  # noqa: E402
    RS,
    RSWithDynamicSatisfactionLevel,
    SATUCBPlus,
    SoftSatisficing,
    TS,
)

# Paper defaults (Sec. 6.1 and Fig. 4).
DEFAULT_NUM_ARMS = 8
DEFAULT_NUM_RUNS = 1_000
DEFAULT_HORIZON = 150_000

# case key -> (satisfaction level spec, legend label)
SATISFACTION_CASES: dict[str, tuple[str | float, str]] = {
    "s_opt": ("s_opt", "S_opt"),
    "s_1_0": (1.0, "1.0"),
}

# method key -> (policy class, takes a satisfaction level, legend template, seed offset)
METHODS: dict[str, tuple[type, bool, str, int]] = {
    "RS": (RS, True, "RS S = {label}", 10_000_000),
    "RS_dynamic": (RSWithDynamicSatisfactionLevel, True, "RS S0 = {label}", 20_000_000),
    "SAT-UCB+": (SATUCBPlus, True, "SAT-UCB+ S = {label}", 30_000_000),
    "Softsatisficing": (SoftSatisficing, True, "Softsatisficing S = {label}", 40_000_000),
    "TS": (TS, False, "TS", 50_000_000),
}
# TS is the optimizing baseline and appears only in the S_opt figure.
METHODS_BY_CASE = {
    "s_opt": ("RS", "RS_dynamic", "SAT-UCB+", "Softsatisficing", "TS"),
    "s_1_0": ("RS", "RS_dynamic", "SAT-UCB+", "Softsatisficing"),
}


@dataclass
class Experiment2CaseBundle:
    """Batch results keyed by case key, then by legend label."""

    cases: dict[str, dict[str, BatchResult]]


def probabilities_for_seed(run_seed: int, *, num_arms: int) -> np.ndarray:
    """True reward probabilities of simulation `run_seed` (`Uniform(0, 1)`)."""

    return sample_bandit_probabilities(num_arms=num_arms, seed=run_seed)


def resolve_satisfaction_level(probabilities: Sequence[float], spec: str | float) -> float:
    if spec == "s_opt":
        return optimal_satisfaction_level(probabilities)
    return float(spec)


def make_policy(run_seed: int, *, method_key: str, case_key: str, num_arms: int):
    """Build the policy for one simulation (module-level so it can be pickled)."""

    policy_cls, uses_level, _, seed_offset = METHODS[method_key]
    kwargs: dict[str, Any] = {"seed": run_seed + seed_offset}
    if uses_level:
        spec, _ = SATISFACTION_CASES[case_key]
        probabilities = probabilities_for_seed(run_seed, num_arms=num_arms)
        kwargs["satisfaction_level"] = resolve_satisfaction_level(probabilities, spec)
    return policy_cls(num_arms, **kwargs)


def run_experiment2(
    *,
    num_runs: int = DEFAULT_NUM_RUNS,
    horizon: int = DEFAULT_HORIZON,
    seed: int = 0,
    num_arms: int = DEFAULT_NUM_ARMS,
    cases: Sequence[str] = tuple(SATISFACTION_CASES),
    workers: int = 1,
) -> Experiment2CaseBundle:
    """Run every method of every requested satisfaction case.

    Simulation `i` uses seed `seed + i` for its bandit instance, which is shared
    by all methods; each method has its own deterministic policy seed.
    """

    bundle: dict[str, dict[str, BatchResult]] = {}
    for case_key in cases:
        _, case_label = SATISFACTION_CASES[case_key]
        batches: dict[str, BatchResult] = {}
        for method_key in METHODS_BY_CASE[case_key]:
            legend = METHODS[method_key][2].format(label=case_label)
            config = {
                "experiment": {"name": "exp2_satisficing_rl", "case": case_key},
                "method": {"name": method_key, "label": legend},
                "environment": {"num_arms": num_arms, "horizon": horizon},
            }
            batches[legend] = run_many(
                partial(make_policy, method_key=method_key, case_key=case_key, num_arms=num_arms),
                num_runs=num_runs,
                horizon=horizon,
                seed=seed,
                probabilities_factory=partial(probabilities_for_seed, num_arms=num_arms),
                num_arms=num_arms,
                config=config,
                record=("regret",),
                workers=workers,
            )
        bundle[case_key] = batches
    return Experiment2CaseBundle(cases=bundle)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Experiment 2 (paper Sec. 6).")
    parser.add_argument("--num-runs", type=int, default=DEFAULT_NUM_RUNS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--num-arms", type=int, default=DEFAULT_NUM_ARMS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=list(SATISFACTION_CASES), default=list(SATISFACTION_CASES))
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bundle = run_experiment2(
        num_runs=args.num_runs,
        horizon=args.horizon,
        seed=args.seed,
        num_arms=args.num_arms,
        cases=args.cases,
        workers=args.workers,
    )
    payload = {
        case_key: {label: batch.summary for label, batch in batches.items()}
        for case_key, batches in bundle.cases.items()
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.output_dir is not None:
        from rs_acb.plotting import save_experiment2_figures

        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for case_key, batches in bundle.cases.items():
            np.savez_compressed(
                args.output_dir / f"exp2_{case_key}_regret.npz",
                **{label: batch.history["regret"] for label, batch in batches.items()},
            )
        save_experiment2_figures(bundle.cases, args.output_dir / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
