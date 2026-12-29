# Experiment 1: stationary and shuffled tasks (paper Sec. 5, Fig. 4)

Eight arms with reward probabilities `i / 9`, 200 simulations, 40,000 steps. In
the shuffled task the probabilities are shuffled once at step 10,000, and the
optimal arm always moves. The first 80 steps select the arms in turn (10 times
each); selection is greedy afterwards. All models face the same schedule and
the same random numbers for the rewards.

ACB uses `S = S_opt` (about 0.833). The prior mean of Forgetful-Bayes and
Standard-Bayes (`alpha_0 + beta_0 = 4`) and `mu` and the initial value of FQL
are also `S_opt`; the other parameters follow the two-armed task.

```bash
PYTHONPATH=src python experiments/exp1_nonstationary/run.py --workers 8 --output-dir outputs/exp1_nonstationary
```

Outputs:

- `nonstationary_runs.csv`: per simulation, the final regret,
  `last_increase_step`, the step of the last increase in regret (to the next
  multiple of 100), and `final_optimal_share`, the share of the last 1,000 steps in which the
  (current) optimal arm was selected
- `nonstationary_curves.csv`: mean cumulative regret and its 95% CI every 100
  steps
- `nonstationary_regret.npz`: cumulative regret of every simulation every 100
  steps
- `nonstationary_row.{pdf,png}`: Fig. 4 (redraw with `plot.py`)

The command also prints, for every model and task, the final regret, the last
increase in regret of the slowest simulation, and the numbers of simulations
whose regret increased in the last 10,000 steps and that selected the optimal
arm in more than half of the last 1,000 steps. The paper reports these numbers
in the text.
