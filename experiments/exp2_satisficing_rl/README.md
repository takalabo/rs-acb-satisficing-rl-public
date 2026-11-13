# Experiment 2

Performance comparison of satisficing RL methods (paper Sec. 6, Fig. 4).

## Methods

Defined in `methods.py`:

- `RS`: fixed satisfaction level `S` (paper eq:rs, eq:rs_action_selection)
- `RSWithDynamicSatisfactionLevel`: RS + dynamic satisfaction-level strategy,
  initial level `S_0` (paper Algorithm 1, Appendix B)
- `SATUCBPlus`: SAT-UCB+ (paper eq:sat_ucb_plus_action_selection)
- `SoftSatisficing`: Softsatisficing (paper eq:softsatisficing)
- `TS`: Thompson Sampling with a `Beta(1, 1)` prior; `S_opt` figure only

## Cases

- `s_opt`: `S = S_opt = (E[r_1st] + E[r_2nd]) / 2`, computed per simulation
- `s_1_0`: `S = 1.0`

## Run

Paper scale (8 arms, 1,000 simulations, 150,000 steps are the defaults):

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --workers 8 --output-dir outputs/exp2
```

Quick check:

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --cases s_opt --num-runs 10 --horizon 1000 --output-dir outputs/exp2-debug
```

Outputs in the selected directory: `figures/exp2_s_opt_regret.png`,
`figures/exp2_s_1_0_regret.png`, `exp2_<case>_regret.npz`, and `summary.json`.
