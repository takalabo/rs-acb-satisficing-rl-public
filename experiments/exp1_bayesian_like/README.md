# Experiment 1: two-armed task (paper Sec. 5, Fig. 3)

Agents (`methods.py`): `StandardBayes`, `ForgetfulBayes`, `ACB`, `FQL`.

## Fig. 3 (a)-(c): `run.py`

Arms `[0.2, 0.8]`, 10 simulations averaged, 10,000 steps, alternating selection
for the first 100 steps and greedy selection afterwards. `S = mu = 0.6`,
`alpha_0 = 2.4`, `beta_0 = 1.6`, Forgetful-Bayes `gamma = 0.95`, FQL
`alpha = 0.1` and `alpha_F = 0.8`, ACB and FQL initial value 0.6 and initial
counts `1e-4`.

```bash
PYTHONPATH=src python experiments/exp1_bayesian_like/run.py --output-dir outputs/exp1
```

Outputs: `exp1_traces.csv` (one row per agent, step, and arm; the mean and the
bounds of its 95% bootstrap confidence interval, `*_ci_low` and `*_ci_high`),
`exp1_meta.json`, and the three rows of the figure,
`bayes-compared-results-top.pdf` (internal action counts), `-middle.pdf`
(posterior mean), and `-bottom.pdf` (`alpha_0`, `beta_0`, and
`alpha_0 / (alpha_0 + beta_0)`). Traces record the state at the start of each
step, so step 1 shows the initial prior. The count, `alpha_0`, and `beta_0`
panels add 1 before taking the log so that values near zero stay visible. Bands
show the 95% confidence intervals of the mean.

The tick labels of the paper figure follow matplotlib 3.10.0
(`python -m pip install -e .[paper]`); other versions choose different ones.

## Fig. 3 (d): `s_levels.py`

ACB alone on the same task with `S` = 0.1 (below both arms), 0.6 (between the
arms), and 0.9 (above both arms), 100 simulations each. The initial sample mean
of each arm is `S`.

```bash
PYTHONPATH=src python experiments/exp1_bayesian_like/s_levels.py --output-dir outputs/exp1_s_levels
```

Outputs: `exp1_s_levels_traces.csv` (same `*_ci_low` and `*_ci_high` columns) and
`bayes-compared-results-s-levels.{pdf,png}`. `--plot-only` redraws the figure
from the CSV.
