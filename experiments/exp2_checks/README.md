# Experiment 2: supporting checks

Two results that the paper reports in the text, without a figure.

## Raising times of RS-CBA (Sec. 6.3)

Changes only the steps at which RS-CBA raises the satisfaction level, from
`t = 4^l` to `t = l^2` (`K = 8` evenly spaced arms, `S_0 = S_opt`,
100 simulations, 10,000 steps). The mean final regret rises from 35.4 to 219.2.
Runs in less than a minute.

```bash
PYTHONPATH=src python experiments/exp2_checks/raising_times.py
```

## Initial values of Algorithm 1 (Appendix B)

Varies the initial trial count (`1e-6` to 1) and the initial sample mean (0 or
1) of the dynamically adjusted RS, with `K` = 8 and 16, six initial
satisfaction levels, 200 simulations, and 20,000 steps (about 2 CPU-hours).

```bash
PYTHONPATH=src python experiments/exp2_checks/algorithm1_initial_values.py --workers 8 --output-dir outputs/exp2_checks
```

Output: `algorithm1_initial_values.csv` (mean, 95% CI, and median of the final
regret per setting).
