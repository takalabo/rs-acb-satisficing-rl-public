"""Experiment 1 agents (paper Sec. 4 and Sec. 5).

Each agent exposes the same small interface used by `run.py`:

- `select(forced_action=None)`: return `forced_action` if given, else the
  greedy (argmax) arm of `estimates()`.
- `update(action, reward)`
- `estimates()`: the posterior mean or its Bayesian-like counterpart.
- `internal_counts()`: the count variable plotted for Memory Persistence.
- `initial_prior()`: the initial-prior parameters `(alpha_0, beta_0)` plotted
  for Initial Belief Variability.
"""

from __future__ import annotations

import numpy as np


class _Agent:
    def select(self, forced_action: int | None = None) -> int:
        if forced_action is not None:
            return int(forced_action)
        return int(np.argmax(self.estimates()))

    def update(self, action: int, reward: int) -> None:
        raise NotImplementedError

    def estimates(self) -> np.ndarray:
        raise NotImplementedError

    def internal_counts(self) -> np.ndarray:
        raise NotImplementedError

    def initial_prior(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class StandardBayes(_Agent):
    """Exact Beta-Bernoulli posterior with prior `Beta(alpha_0, beta_0)`."""

    def __init__(self, num_arms: int, *, alpha0: float, beta0: float):
        self.a0 = np.full(num_arms, alpha0, dtype=float)
        self.b0 = np.full(num_arms, beta0, dtype=float)
        self.a = self.a0.copy()
        self.b = self.b0.copy()

    def update(self, action: int, reward: int) -> None:
        self.a[action] += reward
        self.b[action] += 1 - reward

    def estimates(self) -> np.ndarray:
        return self.a / (self.a + self.b)

    def internal_counts(self) -> np.ndarray:
        return self.a + self.b - (self.a0 + self.b0)

    def initial_prior(self) -> tuple[np.ndarray, np.ndarray]:
        return self.a0.copy(), self.b0.copy()


class ForgetfulBayes(StandardBayes):
    """Dynamic Belief Model (Zhang & Yu, 2013), paper eq:dbm_prior.

    The prior at each step mixes the previous posterior (weight `gamma`) with the
    initial prior (weight `1 - gamma`), applied here to the Beta parameters.
    """

    def __init__(self, num_arms: int, *, alpha0: float, beta0: float, gamma: float):
        super().__init__(num_arms, alpha0=alpha0, beta0=beta0)
        self.gamma = float(gamma)

    def update(self, action: int, reward: int) -> None:
        unchosen = np.arange(self.a.size) != action
        self.a[unchosen] = self.gamma * self.a[unchosen] + (1.0 - self.gamma) * self.a0[unchosen]
        self.b[unchosen] = self.gamma * self.b[unchosen] + (1.0 - self.gamma) * self.b0[unchosen]
        self.a[action] = self.gamma * self.a[action] + reward
        self.b[action] = self.gamma * self.b[action] + (1 - reward)


class ACB(_Agent):
    """Attention Competitive Bayes: the Bayesian-like reading of RS (paper Sec. 4).

    Estimate `q_i = S + rho_i (r_bar_i - S)` (paper eq:attention_bayes) with the effective
    initial prior `alpha_0 = S (N - n_i)`, `beta_0 = (1 - S)(N - n_i)`.
    """

    def __init__(
        self,
        num_arms: int,
        *,
        satisfaction_level: float,
        initial_action_value: float,
        initial_trial_count: float,
    ):
        self.S = float(satisfaction_level)
        self.V = np.full(num_arms, initial_action_value, dtype=float)
        self.n = np.full(num_arms, initial_trial_count, dtype=float)

    def update(self, action: int, reward: int) -> None:
        step_size = 1.0 / (1.0 + self.n[action])
        self.V[action] += step_size * (reward - self.V[action])
        self.n[action] += 1.0

    def estimates(self) -> np.ndarray:
        rho = self.n / np.sum(self.n)
        return self.S + rho * (self.V - self.S)

    def internal_counts(self) -> np.ndarray:
        return self.n.copy()

    def initial_prior(self) -> tuple[np.ndarray, np.ndarray]:
        prior_strength = np.sum(self.n) - self.n
        return self.S * prior_strength, (1.0 - self.S) * prior_strength


class FQL(_Agent):
    """Forgetful Q-learning (Toyama et al., 2019), paper eq:forgetting_update and Appendix A.

    Unchosen arms relax toward `mu` with forgetting rate `alpha_F`. Internal
    counts follow paper eq:fql_action_counts_update: `n += alpha` (chosen), `n *= 1 - alpha_F`
    (unchosen). The Bayesian-like prior is `alpha_0 = mu / alpha_F`,
    `beta_0 = (1 - mu) / alpha_F`.
    """

    def __init__(
        self,
        num_arms: int,
        *,
        mu: float,
        initial_action_value: float,
        initial_trial_count: float,
        learning_rate: float = 0.1,
        forgetting_rate: float = 0.8,
    ):
        self.mu = float(mu)
        self.learning_rate = float(learning_rate)
        self.forgetting_rate = float(forgetting_rate)
        self.Q = np.full(num_arms, initial_action_value, dtype=float)
        self.n = np.full(num_arms, initial_trial_count, dtype=float)
        self.a0 = np.full(num_arms, self.mu / self.forgetting_rate)
        self.b0 = np.full(num_arms, (1.0 - self.mu) / self.forgetting_rate)

    def update(self, action: int, reward: int) -> None:
        unchosen = np.arange(self.Q.size) != action
        self.Q[unchosen] += self.forgetting_rate * (self.mu - self.Q[unchosen])
        self.n[unchosen] *= 1.0 - self.forgetting_rate
        self.Q[action] += self.learning_rate * (reward - self.Q[action])
        self.n[action] += self.learning_rate

    def estimates(self) -> np.ndarray:
        return self.Q.copy()

    def internal_counts(self) -> np.ndarray:
        return self.n.copy()

    def initial_prior(self) -> tuple[np.ndarray, np.ndarray]:
        return self.a0.copy(), self.b0.copy()
