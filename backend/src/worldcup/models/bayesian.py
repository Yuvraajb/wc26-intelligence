"""Bayesian Poisson attack/defense model with Laplace-approximated posteriors.

Generative model (Maher/Dixon-Coles family):

    home_goals ~ Poisson(exp(mu + h*home_ind + attack[home] - defense[away]))
    away_goals ~ Poisson(exp(mu + attack[away] - defense[home]))

with Gaussian priors on every parameter and exponential time-decay weights on
match likelihoods. Inference is hand-rolled rather than delegated to a PPL:

* MAP via L-BFGS with analytic gradients,
* posterior covariance via the (diagonal) observed Fisher information —
  exact for the Poisson log-link, no finite differences,
* predictive uncertainty by sampling parameters from the Laplace posterior,
* a Dixon-Coles low-score correlation correction fitted by 1-D search.

Because the posterior is explicit, Bayesian *updating* is trivial: refit with
new matches warm-started from the previous MAP and watch the credible
intervals move — exposed via :func:`posterior_evolution`.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

log = logging.getLogger(__name__)

MAX_GOALS = 10


class BayesianPoissonModel:
    def __init__(
        self,
        prior_sigma: float = 0.3,
        half_life_years: float = 4.0,
        window_years: float = 15.0,
    ) -> None:
        self.prior_sigma = prior_sigma
        self.half_life_years = half_life_years
        self.window_years = window_years
        self.teams: list[str] = []
        self.team_index: dict[str, int] = {}
        self.mu = 0.1
        self.home_adv = 0.25
        self.attack: np.ndarray | None = None
        self.defense: np.ndarray | None = None
        self.attack_sd: np.ndarray | None = None
        self.defense_sd: np.ndarray | None = None
        self.mu_sd = 1.0
        self.home_sd = 0.5
        self.rho = 0.0
        self.as_of: pd.Timestamp | None = None

    # -------------------------------------------------------------------- fit

    def fit(
        self,
        matches: pd.DataFrame,
        as_of: pd.Timestamp | None = None,
        warm_start: "BayesianPoissonModel | None" = None,
    ) -> "BayesianPoissonModel":
        as_of = as_of or matches["date"].max()
        self.as_of = as_of
        window = matches[
            (matches["date"] <= as_of)
            & (matches["date"] > as_of - pd.Timedelta(days=365.25 * self.window_years))
        ]
        self.teams = sorted(set(window["home_team"]) | set(window["away_team"]))
        self.team_index = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)

        hi = window["home_team"].map(self.team_index).to_numpy()
        ai = window["away_team"].map(self.team_index).to_numpy()
        yh = window["home_score"].to_numpy(dtype=float)
        ya = window["away_score"].to_numpy(dtype=float)
        home_ind = (~window["neutral"].to_numpy()).astype(float)
        age_years = (as_of - window["date"]).dt.days.to_numpy() / 365.25
        w = np.exp(-age_years * math.log(2.0) / self.half_life_years)

        sig2 = self.prior_sigma**2

        def unpack(theta: np.ndarray):
            return theta[0], theta[1], theta[2 : 2 + n], theta[2 + n :]

        def neg_log_posterior(theta: np.ndarray):
            mu, h, a, d = unpack(theta)
            log_lh = mu + h * home_ind + a[hi] - d[ai]
            log_la = mu + a[ai] - d[hi]
            lh, la = np.exp(log_lh), np.exp(log_la)
            ll = np.sum(w * (yh * log_lh - lh + ya * log_la - la))
            ll -= np.sum(a**2 + d**2) / (2 * sig2) + mu**2 / 2.0 + h**2 / (2 * 0.5**2)

            rh = w * (yh - lh)  # weighted residuals
            ra = w * (ya - la)
            g_mu = np.sum(rh + ra) - mu
            g_h = np.sum(rh * home_ind) - h / 0.5**2
            g_a = np.zeros(n)
            g_d = np.zeros(n)
            np.add.at(g_a, hi, rh)
            np.add.at(g_a, ai, ra)
            np.add.at(g_d, ai, -rh)
            np.add.at(g_d, hi, -ra)
            g_a -= a / sig2
            g_d -= d / sig2
            grad = np.concatenate(([g_mu, g_h], g_a, g_d))
            return -ll, -grad

        if warm_start is not None and warm_start.attack is not None:
            a0 = np.zeros(n)
            d0 = np.zeros(n)
            for t, i in self.team_index.items():
                j = warm_start.team_index.get(t)
                if j is not None:
                    a0[i] = warm_start.attack[j]
                    d0[i] = warm_start.defense[j]
            theta0 = np.concatenate(([warm_start.mu, warm_start.home_adv], a0, d0))
        else:
            theta0 = np.concatenate(([0.1, 0.25], np.zeros(2 * n)))

        res = minimize(neg_log_posterior, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.mu, self.home_adv, self.attack, self.defense = unpack(res.x)

        # Diagonal observed Fisher information (exact for Poisson log-link).
        log_lh = self.mu + self.home_adv * home_ind + self.attack[hi] - self.defense[ai]
        log_la = self.mu + self.attack[ai] - self.defense[hi]
        lh, la = np.exp(log_lh), np.exp(log_la)
        info_a = np.full(n, 1.0 / sig2)
        info_d = np.full(n, 1.0 / sig2)
        np.add.at(info_a, hi, w * lh)
        np.add.at(info_a, ai, w * la)
        np.add.at(info_d, ai, w * lh)
        np.add.at(info_d, hi, w * la)
        self.attack_sd = 1.0 / np.sqrt(info_a)
        self.defense_sd = 1.0 / np.sqrt(info_d)
        self.mu_sd = 1.0 / math.sqrt(np.sum(w * (lh + la)) + 1.0)
        self.home_sd = 1.0 / math.sqrt(np.sum(w * home_ind * lh) + 1.0 / 0.5**2)

        self._fit_rho(lh, la, yh, ya, w)
        log.info(
            "bayesian fit: %d teams, %d matches, mu=%.3f home_adv=%.3f rho=%.3f",
            n,
            len(window),
            self.mu,
            self.home_adv,
            self.rho,
        )
        return self

    def _fit_rho(self, lh, la, yh, ya, w) -> None:
        """1-D search for the Dixon-Coles low-score correlation parameter."""

        def tau(rho: float) -> np.ndarray:
            t = np.ones_like(lh)
            m00 = (yh == 0) & (ya == 0)
            m01 = (yh == 0) & (ya == 1)
            m10 = (yh == 1) & (ya == 0)
            m11 = (yh == 1) & (ya == 1)
            t[m00] = 1 - lh[m00] * la[m00] * rho
            t[m01] = 1 + lh[m01] * rho
            t[m10] = 1 + la[m10] * rho
            t[m11] = 1 - rho
            return t

        grid = np.linspace(-0.15, 0.15, 61)
        best_rho, best_ll = 0.0, -np.inf
        for rho in grid:
            t = tau(rho)
            if (t <= 0).any():
                continue
            ll = float(np.sum(w * np.log(t)))
            if ll > best_ll:
                best_ll, best_rho = ll, rho
        self.rho = float(best_rho)

    # ------------------------------------------------------------- prediction

    def _params_for(self, team: str) -> tuple[float, float, float, float]:
        """(attack, defense, attack_sd, defense_sd); prior for unseen teams."""
        i = self.team_index.get(team)
        if i is None:
            return 0.0, 0.0, self.prior_sigma, self.prior_sigma
        return float(self.attack[i]), float(self.defense[i]), float(self.attack_sd[i]), float(self.defense_sd[i])

    def expected_goals(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        ah, dh, _, _ = self._params_for(home)
        aa, da, _, _ = self._params_for(away)
        h = 0.0 if neutral else self.home_adv
        return math.exp(self.mu + h + ah - da), math.exp(self.mu + aa - dh)

    def score_grid(self, home: str, away: str, neutral: bool = True, max_goals: int = MAX_GOALS) -> np.ndarray:
        """Joint score probability matrix P(home=i, away=j) with DC correction."""
        lh, la = self.expected_goals(home, away, neutral)
        gh = poisson.pmf(np.arange(max_goals + 1), lh)
        ga = poisson.pmf(np.arange(max_goals + 1), la)
        grid = np.outer(gh, ga)
        grid[0, 0] *= max(1 - lh * la * self.rho, 1e-9)
        grid[0, 1] *= max(1 + lh * self.rho, 1e-9)
        grid[1, 0] *= max(1 + la * self.rho, 1e-9)
        grid[1, 1] *= max(1 - self.rho, 1e-9)
        return grid / grid.sum()

    def predict_proba_match(self, home: str, away: str, neutral: bool = True) -> np.ndarray:
        grid = self.score_grid(home, away, neutral)
        p_home = float(np.tril(grid, -1).sum())  # home goals > away goals (rows > cols)
        p_draw = float(np.trace(grid))
        p_away = float(np.triu(grid, 1).sum())
        return np.array([p_home, p_draw, p_away])

    def predict_proba_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        """Vectorized W/D/L probabilities for (home_team, away_team, neutral) rows."""
        get_a = np.vectorize(lambda t: self._params_for(t)[0])
        get_d = np.vectorize(lambda t: self._params_for(t)[1])
        h = np.where(pairs["neutral"].to_numpy(), 0.0, self.home_adv)
        lh = np.exp(self.mu + h + get_a(pairs["home_team"]) - get_d(pairs["away_team"]))
        la = np.exp(self.mu + get_a(pairs["away_team"]) - get_d(pairs["home_team"]))
        ks = np.arange(MAX_GOALS + 1)
        ph = poisson.pmf(ks[None, :], lh[:, None])  # (n, G+1)
        pa = poisson.pmf(ks[None, :], la[:, None])
        cdf_a = np.cumsum(pa, axis=1)
        p_draw = np.sum(ph * pa, axis=1)
        p_home = np.sum(ph[:, 1:] * cdf_a[:, :-1], axis=1)
        p_away = 1.0 - p_home - p_draw
        out = np.stack([p_home, p_draw, np.clip(p_away, 1e-9, 1)], axis=1)
        return out / out.sum(axis=1, keepdims=True)

    def predict_with_uncertainty(
        self, home: str, away: str, neutral: bool = True, n_samples: int = 400, seed: int = 0
    ) -> dict:
        """Posterior predictive W/D/L with credible intervals from Laplace draws."""
        rng = np.random.default_rng(seed)
        ah, dh, ah_sd, dh_sd = self._params_for(home)
        aa, da, aa_sd, da_sd = self._params_for(away)
        h = 0.0 if neutral else self.home_adv
        mu_s = rng.normal(self.mu, self.mu_sd, n_samples)
        lh = np.exp(mu_s + h + rng.normal(ah, ah_sd, n_samples) - rng.normal(da, da_sd, n_samples))
        la = np.exp(mu_s + rng.normal(aa, aa_sd, n_samples) - rng.normal(dh, dh_sd, n_samples))
        ks = np.arange(MAX_GOALS + 1)
        ph = poisson.pmf(ks[None, :], lh[:, None])
        pa = poisson.pmf(ks[None, :], la[:, None])
        cdf_a = np.cumsum(pa, axis=1)
        p_draw = np.sum(ph * pa, axis=1)
        p_home = np.sum(ph[:, 1:] * cdf_a[:, :-1], axis=1)
        p_away = np.clip(1.0 - p_home - p_draw, 0, 1)
        samples = np.stack([p_home, p_draw, p_away], axis=1)
        mean = self.predict_proba_match(home, away, neutral)
        lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
        return {
            "probs": mean.tolist(),
            "ci_low": lo.tolist(),
            "ci_high": hi.tolist(),
            "expected_goals": list(self.expected_goals(home, away, neutral)),
        }

    def sample_posterior(self, seed: int = 0) -> "BayesianPoissonModel":
        """A copy of the model with parameters drawn from the Laplace posterior."""
        rng = np.random.default_rng(seed)
        clone = BayesianPoissonModel(self.prior_sigma, self.half_life_years, self.window_years)
        clone.teams, clone.team_index = self.teams, self.team_index
        clone.mu = float(rng.normal(self.mu, self.mu_sd))
        clone.home_adv = float(rng.normal(self.home_adv, self.home_sd))
        clone.attack = rng.normal(self.attack, self.attack_sd)
        clone.defense = rng.normal(self.defense, self.defense_sd)
        clone.attack_sd, clone.defense_sd = self.attack_sd, self.defense_sd
        clone.mu_sd, clone.home_sd, clone.rho, clone.as_of = self.mu_sd, self.home_sd, self.rho, self.as_of
        return clone

    def posterior_summary(self, team: str) -> dict:
        a, d, a_sd, d_sd = self._params_for(team)
        return {
            "team": team,
            "attack": a,
            "attack_sd": a_sd,
            "defense": d,
            "defense_sd": d_sd,
            "strength": a + d,
        }


def posterior_evolution(
    matches: pd.DataFrame, team: str, n_steps: int = 10, **model_kwargs
) -> list[dict]:
    """Sequential Bayesian updating demo for one team.

    Refits the posterior before each of the team's last ``n_steps`` matches
    (warm-started), recording the prior prediction for that match and the
    posterior attack/defense credible intervals — i.e. how belief shifts as
    evidence arrives.
    """
    team_matches = matches[
        (matches["home_team"] == team) | (matches["away_team"] == team)
    ].tail(n_steps)
    steps: list[dict] = []
    prev: BayesianPoissonModel | None = None
    for m in team_matches.itertuples(index=False):
        model = BayesianPoissonModel(**model_kwargs)
        model.fit(matches[matches["date"] < m.date], as_of=m.date, warm_start=prev)
        is_home = m.home_team == team
        opponent = m.away_team if is_home else m.home_team
        probs = model.predict_proba_match(m.home_team, m.away_team, bool(m.neutral))
        p_win = float(probs[0] if is_home else probs[2])
        summary = model.posterior_summary(team)
        actual = "win" if (m.home_score > m.away_score) == is_home and m.home_score != m.away_score else (
            "draw" if m.home_score == m.away_score else "loss"
        )
        steps.append(
            {
                "date": str(pd.Timestamp(m.date).date()),
                "opponent": opponent,
                "is_home": is_home,
                "predicted_win_prob": p_win,
                "actual": actual,
                "score": f"{m.home_score}-{m.away_score}",
                **{k: v for k, v in summary.items() if k != "team"},
            }
        )
        prev = model
    return steps
