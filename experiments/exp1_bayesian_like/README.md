# Experiment 1

Comparison of ACB and existing Bayesian methods (paper Sec. 5, Fig. 3).

Agents (`methods.py`): `StandardBayes`, `ForgetfulBayes`, `ACB`, `FQL`.

Settings (defaults in `run.py`, from paper Sec. 5.1): arms `[0.2, 0.8]`,
10 simulations averaged, 10,000 steps, alternating selection for the first
100 steps and greedy selection afterwards, `S = mu = 0.6`, `alpha_0 = 2.4`,
`beta_0 = 1.6`, ACB/FQL initial value 0.6 and initial counts `1e-4`, FQL
`alpha = 0.1` and `alpha_F = 0.8`. The Forgetful-Bayes weight
`gamma = 0.95` is not stated in the paper and follows the original notebook.

## Run

```bash
PYTHONPATH=src python experiments/exp1_bayesian_like/run.py --output-dir outputs/exp1
```

Output: `exp1_bayesian_like_internal_dynamics.png`. The count and
`alpha_0`/`beta_0` panels add 1 before taking the log so that values near zero
stay visible.
