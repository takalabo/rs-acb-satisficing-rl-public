# rs-acb-satisficing-rl

Experimental code for the paper

> Moto Shinriki, Yu Kono, and Tatsuji Takahashi.
> *Satisficing as competitive Bayesian weighting: a minimal model of
> goal-directed choice under an unattained target.*

The code reproduces the two experiments of the paper on Bernoulli bandits:

- Experiment 1 (Sec. 5, Fig. 3): internal dynamics of Standard-Bayes,
  Forgetful-Bayes, Attention Competitive Bayes (ACB), and FQL (Memory
  Persistence, Belief Relaxation, Initial Belief Variability).
- Experiment 2 (Sec. 6, Fig. 4): cumulative regret of Risk-sensitive
  Satisficing (RS), RS with the dynamic satisfaction-level strategy, SAT-UCB+,
  Softsatisficing, and Thompson Sampling.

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

### Experiment 1

```bash
PYTHONPATH=src python experiments/exp1_bayesian_like/run.py --output-dir outputs/exp1
```

Runs in a few seconds and writes
`outputs/exp1/exp1_bayesian_like_internal_dynamics.png` (Fig. 3).

### Experiment 2

Paper scale (8 arms, 1,000 simulations, 150,000 steps; about 15 CPU-hours):

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --workers 8 --output-dir outputs/exp2
```

`--workers` spreads the simulations over processes; each simulation is seeded
by its index, so the results do not depend on the number of workers.
Quick check:

```bash
PYTHONPATH=src python experiments/exp2_satisficing_rl/run.py --num-runs 20 --horizon 5000 --output-dir outputs/exp2-debug
```

Outputs: `figures/exp2_s_opt_regret.png` (Fig. 4a),
`figures/exp2_s_1_0_regret.png` (Fig. 4b), `exp2_<case>_regret.npz` (mean
regret curves per method), and `summary.json` (mean and standard deviation of
the final regret).

See `experiments/exp1_bayesian_like/README.md` and
`experiments/exp2_satisficing_rl/README.md` for the settings of each
experiment.

## Repository layout

- `src/rs_acb/`: shared core
  - `bandit.py`: Bernoulli bandit environment
  - `metrics.py`: optimal satisfaction level `S_opt` and regret
  - `runner.py`, `results.py`: simulation runners and result containers
  - `plotting/exp2.py`: Experiment 2 figures
- `experiments/exp1_bayesian_like/`: Experiment 1 agents, runner, and figure
- `experiments/exp2_satisficing_rl/`: Experiment 2 policies, runner, and figures

## Paper-to-code correspondence

| Paper | Code |
| --- | --- |
| Sec. 2.1: optimal satisfaction level `S_opt`, regret | `src/rs_acb/metrics.py` |
| Sec. 3.1: RS value and action selection | `experiments/exp2_satisficing_rl/methods.py::RS` |
| Sec. 4: RS as ACB (`mu_0 = S`, `m_0 = N - n_i`) | `experiments/exp1_bayesian_like/methods.py::ACB` |
| Sec. 5: Standard-Bayes, Forgetful-Bayes | `experiments/exp1_bayesian_like/methods.py::StandardBayes`, `ForgetfulBayes` |
| Sec. 5.1, Appendix A: FQL and its internal counts | `experiments/exp1_bayesian_like/methods.py::FQL` |
| Sec. 5.1: Experiment 1 settings | `experiments/exp1_bayesian_like/run.py` |
| Sec. 6: SAT-UCB+ | `experiments/exp2_satisficing_rl/methods.py::SATUCBPlus` |
| Sec. 6: Softsatisficing | `experiments/exp2_satisficing_rl/methods.py::SoftSatisficing` |
| Sec. 6: Thompson Sampling (`Beta(1, 1)` prior) | `experiments/exp2_satisficing_rl/methods.py::TS` |
| Algorithm 1, Appendix B: dynamic satisfaction-level strategy | `experiments/exp2_satisficing_rl/methods.py::RSWithDynamicSatisfactionLevel` |
| Sec. 6.1: Experiment 2 settings | `experiments/exp2_satisficing_rl/run.py` |

## License

See `LICENSE`.
