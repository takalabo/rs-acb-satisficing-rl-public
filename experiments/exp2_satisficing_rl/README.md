# Experiment 2: regret over time (paper Sec. 6, Fig. 5)

Eight arms with reward probabilities from `Uniform(0, 1)`, 1,000 simulations,
150,000 steps, satisfaction levels `S = S_opt` and `S = 1.0`.

## Methods (`methods.py`)

- `RS`: fixed satisfaction level `S`
- `RSWithDynamicSatisfactionLevel` (`RS (adjusted)`): Algorithm 1, initial
  level `S_0`
- `SATUCBPlus` (`SAT-UCB+`)
- `SoftSatisficing` (`Softsatisficing`)
- `RSAdaptiveAspiration` (`RS-AA`): `S_{t+1} = lambda S_t + (1 - lambda) r_t`,
  `lambda = 0.999`
- `RSCaseBasedAspiration` (`RS-CBA`):
  `S_{t+1} = kappa S_t + (1 - kappa) max_i r_bar_i`, and
  `S_{t+1} = max_i r_bar_i + h` at `t = 4^l`; `kappa = 0.9`, `h = 0.01`
- `TS`: `Beta(1, 1)` prior
- `IMED`, `UCB1`
- `OptimisticGreedy` (`Opt-Greedy`): prior `Beta(99, 1)`, greedy on the
  posterior mean

The RS variants and Softsatisficing start from sample means 0.5 and counts
`1e-4`. SAT-UCB+, UCB1, and IMED select each arm once first.

## Run

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --workers 8 --output-dir outputs/exp2
```

Outputs:

- `exp2_checkpoints.csv`: mean cumulative regret and its 95% CI at 200 steps
- `exp2_final_regret.csv`: final regret of every simulation
- `exp2_summary.csv`: mean, 95% CI, and median of the final regret
- `compare-satisficing-rl-regret-row.{pdf,png}`: Fig. 5 (redraw with
  `plot.py`)
