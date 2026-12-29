# Experiment 2: satisfaction level and number of arms (paper Sec. 6, Fig. 6)

Final regret of RS, dynamically adjusted RS, SAT-UCB+, RS-AA, RS-CBA, TS, and
UCB1 for `K` = 2, 4, 8, 16 evenly spaced arms (`i / (K + 1)`) and `S` = 0, 0.1,
..., 1; 200 simulations, 20,000 steps. The methods and their parameters are
those of `experiments/exp2_satisficing_rl/`. TS and UCB1 do not use `S` and run
once per `K`.

```bash
PYTHONPATH=src python experiments/exp2_sweep/run.py --workers 8 --output-dir outputs/exp2_sweep
```

Outputs:

- `sweep_runs.csv`: final regret of every simulation
- `sweep_summary.csv`: mean, 95% CI, and median per `K`, method, and `S` (`S`
  is empty for TS and UCB1)
- `compare-satisficing-rl-sweep.{pdf,png}`: Fig. 6 (redraw with `plot.py`)
