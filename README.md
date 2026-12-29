# rs-acb-satisficing-rl

Experimental code for the paper

> Moto Shinriki, Yu Kono, and Tatsuji Takahashi.
> *Satisficing as competitive Bayesian weighting: a minimal model of
> goal-directed choice under an unattained target.*

The code reproduces the experiments of the paper on Bernoulli bandits:

- Experiment 1 (Sec. 5, Figs. 3 and 4): Standard-Bayes, Forgetful-Bayes,
  Attention Competitive Bayes (ACB), and FQL on a two-armed task, ACB at three
  satisfaction levels, and the four models on stationary and shuffled
  eight-armed tasks.
- Experiment 2 (Sec. 6, Figs. 5 and 6): regret of Risk-sensitive Satisficing
  (RS), dynamically adjusted RS (Algorithm 1), SAT-UCB+, Softsatisficing,
  RS-AA, RS-CBA, TS, IMED, UCB1, and Opt-Greedy.

## Citation

If you use this code, please cite the paper. Bibliographic details (journal,
volume, DOI) will be added here once the paper is published.

```bibtex
@article{shinriki_satisficing_competitive_bayes,
  author = {Shinriki, Moto and Kono, Yu and Takahashi, Tatsuji},
  title  = {Satisficing as competitive {Bayesian} weighting: a minimal model of
            goal-directed choice under an unattained target}
}
```

## Setup

Python 3.11 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .[plot]
```

## Running the experiments

| Paper | Command (`PYTHONPATH=src python ...`) | Figure file |
| --- | --- | --- |
| Fig. 3 (a)-(c) | `experiments/exp1_bayesian_like/run.py --output-dir outputs/exp1` | `bayes-compared-results-{top,middle,bottom}.pdf` |
| Fig. 3 (d) | `experiments/exp1_bayesian_like/s_levels.py --output-dir outputs/exp1_s_levels` | `bayes-compared-results-s-levels.pdf` |
| Fig. 4 | `experiments/exp1_nonstationary/run.py --workers 8 --output-dir outputs/exp1_nonstationary` | `nonstationary_row.pdf` |
| Fig. 5 | `experiments/exp2_satisficing_rl/run.py --workers 8 --output-dir outputs/exp2` | `compare-satisficing-rl-regret-row.pdf` |
| Fig. 6 | `experiments/exp2_sweep/run.py --workers 8 --output-dir outputs/exp2_sweep` | `compare-satisficing-rl-sweep.pdf` |
| Sec. 6.3, raising times of RS-CBA | `experiments/exp2_checks/raising_times.py` | (printed) |
| Appendix B, initial values of Algorithm 1 | `experiments/exp2_checks/algorithm1_initial_values.py --workers 8 --output-dir outputs/exp2_checks` | (CSV) |

The numbers that the paper gives only in the text come from the same commands:

| Paper | Number | Command | Where |
| --- | --- | --- | --- |
| Sec. 5 | step by which ACB selects only the optimal arm in the stationary task (400) | Fig. 4 | printed: last increase in regret |
| Sec. 5 | last increase in the regret of ACB in the shuffled task (step 21,300) | Fig. 4 | printed: last increase in regret |
| Sec. 5 | simulations with the new optimal arm in more than half of the last 1,000 steps (200, 199, 96, 50) | Fig. 4 | printed |
| Sec. 5 | simulations whose regret increased in the last 10,000 steps | Fig. 4 | printed |
| Sec. 6 | mean and median final regret, e.g. the median of dynamically adjusted RS for `S = 1.0` (95.9) | Fig. 5 | printed, `exp2_summary.csv` |

The defaults are the settings of the paper. Fig. 5 takes about 15 CPU-hours and
Fig. 6 about 5; `--workers` spreads the simulations over processes without
changing the results, because each simulation is seeded by its index. For a
quick check, reduce the scale:

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --num-runs 20 --horizon 5000 --workers 4 --output-dir outputs/exp2-debug
```

Every experiment writes the numbers behind its figure as CSV. `run.py
--no-plot` writes only the data, and `plot.py --input-dir <dir> --output-dir
<dir>` in the same directory redraws the figure without rerunning the
simulations (`s_levels.py` uses `--plot-only`). The figures render text with
LaTeX when a `latex` executable is available. Every 95% confidence interval is
the percentile bootstrap with 10,000 resamples of the simulations.

The tick labels of Fig. 3 (a)-(c) in the paper follow matplotlib 3.10.0
(`pip install -e .[paper]`).

See the README of each experiment for its settings and output files.

## Repository layout

- `src/rs_acb/`: shared core
  - `bandit.py`: Bernoulli bandit environment and its reward probabilities
  - `metrics.py`: optimal satisfaction level `S_opt`
  - `runner.py`: simulation runner, regret, and final-regret statistics
  - `stats.py`: bootstrap confidence intervals
  - `table_io.py`: CSV files
  - `plotting/`: shared figure style
- `experiments/exp1_bayesian_like/`: Experiment 1, two-armed task (Fig. 3)
- `experiments/exp1_nonstationary/`: Experiment 1, stationary and shuffled
  eight-armed tasks (Fig. 4)
- `experiments/exp2_satisficing_rl/`: Experiment 2, methods and regret over
  time (Fig. 5)
- `experiments/exp2_sweep/`: Experiment 2, satisfaction level and number of
  arms (Fig. 6)
- `experiments/exp2_checks/`: two supporting checks (Sec. 6.3, Appendix B)

## Paper-to-code correspondence

| Paper | Code |
| --- | --- |
| Sec. 2.1: optimal satisfaction level `S_opt` | `src/rs_acb/metrics.py` |
| Sec. 2.1: regret | `src/rs_acb/runner.py::simulate_regret` |
| Sec. 3: RS value and action selection | `experiments/exp2_satisficing_rl/methods.py::RS` |
| Sec. 4: RS as ACB | `experiments/exp1_bayesian_like/methods.py::ACB` |
| Sec. 5: Standard-Bayes, Forgetful-Bayes | `experiments/exp1_bayesian_like/methods.py::StandardBayes`, `ForgetfulBayes` |
| Sec. 5, Appendix A: FQL and its internal counts | `experiments/exp1_bayesian_like/methods.py::FQL` |
| Sec. 6, Algorithm 1, Appendix B: dynamically adjusted RS | `experiments/exp2_satisficing_rl/methods.py::RSWithDynamicSatisfactionLevel` |
| Sec. 6: SAT-UCB+ | `experiments/exp2_satisficing_rl/methods.py::SATUCBPlus` |
| Sec. 6: Softsatisficing | `experiments/exp2_satisficing_rl/methods.py::SoftSatisficing` |
| Sec. 6: RS-AA | `experiments/exp2_satisficing_rl/methods.py::RSAdaptiveAspiration` |
| Sec. 6: RS-CBA | `experiments/exp2_satisficing_rl/methods.py::RSCaseBasedAspiration` |
| Sec. 6: TS, IMED, UCB1, Opt-Greedy | `experiments/exp2_satisficing_rl/methods.py::TS`, `IMED`, `UCB1`, `OptimisticGreedy` |

## License

See `LICENSE`.
