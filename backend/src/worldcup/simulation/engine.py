"""Vectorized Monte Carlo simulation of the 2026 FIFA World Cup.

Tens of thousands of full tournaments are simulated in numpy. Group matches
sample W/D/L from the stacked ensemble, then a scoreline from the Bayesian
score grid *conditional on that outcome* (so goal-difference tiebreakers stay
consistent with the sampled result). Knockout draws are resolved by a damped
Elo edge for extra time + penalties.

Two uncertainty sources are quantified separately:

* Monte Carlo error  — batch means over the simulation stream,
* parameter (epistemic) uncertainty — the Bayesian component of the ensemble
  is re-drawn from its Laplace posterior and the tournament re-simulated.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from worldcup.simulation.allocation import THIRD_SLOTS, allocate_thirds

log = logging.getLogger(__name__)

STAGES = ["r32", "r16", "qf", "sf", "final", "champion"]


class TournamentSimulator:
    def __init__(self, bundle, cfg: dict) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.letters = list(cfg["groups"].keys())
        self.teams: list[str] = [t for g in cfg["groups"].values() for t in g]
        self.index = {t: i for i, t in enumerate(self.teams)}
        self.hosts = tuple(cfg["hosts"])
        self.elos = np.array([bundle.feature_builder.teams[t].elo for t in self.teams])
        self._pair_cache: dict | None = None
        self.P = self._build_outcome_matrix()
        # extra-time/penalty edge: damped Elo expectation
        elo_exp = 1.0 / (1.0 + 10 ** (-(self.elos[:, None] - self.elos[None, :]) / 400.0))
        p_win_decider = 0.5 + 0.5 * (elo_exp - 0.5)
        self.W = self.P[:, :, 0] + self.P[:, :, 1] * p_win_decider
        self.group_fixtures = self._make_group_fixtures()
        self.score_tables = self._make_score_tables()

    # ------------------------------------------------------------ match model

    def _pair_frame(self) -> pd.DataFrame:
        rows = []
        for i, ti in enumerate(self.teams):
            for j, tj in enumerate(self.teams):
                if i == j:
                    continue
                rows.append(
                    {
                        "home_team": ti,
                        "away_team": tj,
                        "neutral": ti not in self.hosts,
                        "importance_cat": "world_cup",
                    }
                )
        return pd.DataFrame(rows)

    def _build_outcome_matrix(self, bayes_model=None) -> np.ndarray:
        """(48, 48, 3) ensemble outcome probabilities for ordered pairs.

        Base-model probabilities are computed once and cached; posterior draws
        only swap the Bayesian component and re-run the meta-learner.
        """
        pairs = self._pair_frame()
        if self._pair_cache is None:
            out = self.bundle.predict_batch(pairs, per_model=True)
            self._pair_cache = {
                "per_model": out["per_model"],
                "elo_expected": out["features"]["elo_expected_home"].to_numpy(),
            }
        per_model = dict(self._pair_cache["per_model"])
        if bayes_model is not None:
            per_model["bayesian"] = bayes_model.predict_proba_batch(pairs)
        ens = self.bundle.ensemble.predict_proba(per_model, self._pair_cache["elo_expected"])

        n = len(self.teams)
        mat = np.zeros((n, n, 3))
        k = 0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                mat[i, j] = ens[k]
                k += 1
        for i in range(n):
            for j in range(i + 1, n):
                if self.teams[i] not in self.hosts and self.teams[j] not in self.hosts:
                    avg = (mat[i, j] + mat[j, i][::-1]) / 2.0
                    mat[i, j] = avg
                    mat[j, i] = avg[::-1]
        return mat

    def _make_group_fixtures(self) -> list[tuple[int, int]]:
        """72 group fixtures as ordered (i, j) team indices, host listed first."""
        fixtures = []
        for g, names in self.cfg["groups"].items():
            idx = [self.index[t] for t in names]
            for a in range(4):
                for b in range(a + 1, 4):
                    i, j = idx[a], idx[b]
                    if self.teams[j] in self.hosts:
                        i, j = j, i
                    fixtures.append((i, j))
        return fixtures

    def _make_score_tables(self) -> dict:
        """Per fixture: scoreline distributions conditional on W/D/L outcome."""
        tables = {}
        for i, j in self.group_fixtures:
            grid = self.bundle.bayesian.score_grid(
                self.teams[i], self.teams[j], neutral=self.teams[i] not in self.hosts, max_goals=8
            )
            gi, gj = np.meshgrid(np.arange(grid.shape[0]), np.arange(grid.shape[1]), indexing="ij")
            gi, gj, p = gi.ravel(), gj.ravel(), grid.ravel()
            cond = []
            for mask in (gi > gj, gi == gj, gi < gj):
                pm = p[mask]
                pm = pm / pm.sum()
                cond.append({"cum": np.cumsum(pm), "gi": gi[mask], "gj": gj[mask]})
            tables[(i, j)] = cond
        return tables

    # ------------------------------------------------------------- simulation

    def _simulate_groups(self, n_sims: int, rng: np.random.Generator):
        n_teams = len(self.teams)
        points = np.zeros((n_sims, n_teams), dtype=np.int32)
        gd = np.zeros((n_sims, n_teams), dtype=np.int32)
        gf = np.zeros((n_sims, n_teams), dtype=np.int32)

        for i, j in self.group_fixtures:
            p = self.P[i, j]
            outcome = np.searchsorted(np.cumsum(p)[:2], rng.random(n_sims))
            for c, (pts_i, pts_j) in enumerate(((3, 0), (1, 1), (0, 3))):
                mask = outcome == c
                m = int(mask.sum())
                if m == 0:
                    continue
                tab = self.score_tables[(i, j)][c]
                cell = np.searchsorted(tab["cum"], rng.random(m))
                cell = np.minimum(cell, len(tab["gi"]) - 1)
                si, sj = tab["gi"][cell], tab["gj"][cell]
                points[mask, i] += pts_i
                points[mask, j] += pts_j
                gf[mask, i] += si
                gf[mask, j] += sj
                gd[mask, i] += si - sj
                gd[mask, j] += sj - si

        # composite ranking key: points >> goal diff >> goals for >> lots
        key = points * 1e7 + gd * 1e4 + gf * 10 + rng.random((n_sims, n_teams))
        pos: dict[str, list[np.ndarray]] = {}
        thirds_team = np.zeros((n_sims, 12), dtype=np.int64)
        thirds_key = np.zeros((n_sims, 12))
        for gi_, letter in enumerate(self.letters):
            cols = np.arange(4 * gi_, 4 * gi_ + 4)
            order = np.argsort(-key[:, cols], axis=1)  # (n_sims, 4) positions
            ranked = cols[order]
            pos[letter] = [ranked[:, k] for k in range(4)]
            thirds_team[:, gi_] = ranked[:, 2]
            thirds_key[:, gi_] = key[np.arange(n_sims), ranked[:, 2]]
        return points, pos, thirds_team, thirds_key

    def _allocate_thirds(self, n_sims: int, thirds_team: np.ndarray, thirds_key: np.ndarray):
        """Resolve which third goes to which R32 slot, per simulation."""
        order = np.argsort(-thirds_key, axis=1)  # ranked group indices of thirds
        slot_team = {slot: np.full(n_sims, -1, dtype=np.int64) for slot in THIRD_SLOTS}
        letters = self.letters
        for s in range(n_sims):
            ranked_groups = tuple(letters[g] for g in order[s, :8])
            assignment = allocate_thirds(ranked_groups)
            if assignment is None:  # infeasible combination: relax to greedy any-slot
                assignment = {}
                used = set()
                for slot in THIRD_SLOTS:
                    for g in ranked_groups:
                        if g not in used:
                            assignment[slot] = g
                            used.add(g)
                            break
            for slot, g in assignment.items():
                slot_team[slot][s] = thirds_team[s, letters.index(g)]
        return slot_team

    def run(self, n_sims: int = 10_000, seed: int = 7, outcome_matrix: np.ndarray | None = None) -> dict:
        if outcome_matrix is not None:
            self.P = outcome_matrix
        rng = np.random.default_rng(seed)
        n_teams = len(self.teams)
        points, pos, thirds_team, thirds_key = self._simulate_groups(n_sims, rng)
        slot_team = self._allocate_thirds(n_sims, thirds_team, thirds_key)

        winners: dict[int, np.ndarray] = {}
        losers: dict[int, np.ndarray] = {}
        reach = {stage: np.zeros(n_teams) for stage in STAGES}
        sims = np.arange(n_sims)

        def resolve(slot: str) -> np.ndarray:
            if slot.startswith("W"):
                return winners[int(slot[1:])]
            if slot.startswith("3:"):
                return None  # handled via match number
            rank, letter = int(slot[0]) - 1, slot[1]
            return pos[letter][rank]

        def play(match: dict, stage: str) -> None:
            home = resolve(match["home"])
            away = resolve(match["away"])
            if match["away"].startswith("3:"):
                away = slot_team[match["match"]]
            for side in (home, away):
                np.add.at(reach[stage], side, 1)
            u = rng.random(n_sims)
            win_p = self.W[home, away]
            home_wins = u < win_p
            winners[match["match"]] = np.where(home_wins, home, away)
            losers[match["match"]] = np.where(home_wins, away, home)

        for m in self.cfg["round_of_32"]:
            play(m, "r32")
        for m in self.cfg["round_of_16"]:
            play(m, "r16")
        for m in self.cfg["quarterfinals"]:
            play(m, "qf")
        for m in self.cfg["semifinals"]:
            play(m, "sf")
        final = self.cfg["final"]
        play(final, "final")
        champion = winners[final["match"]]
        np.add.at(reach["champion"], champion, 1)

        # third-place match between semifinal losers
        sf_ids = [m["match"] for m in self.cfg["semifinals"]]
        u = rng.random(n_sims)
        l1, l2 = losers[sf_ids[0]], losers[sf_ids[1]]
        third = np.where(u < self.W[l1, l2], l1, l2)

        # Monte Carlo error on the champion probability (batch means)
        n_batches = 20
        batch = np.array_split(champion, n_batches)
        shares = np.stack([np.bincount(b, minlength=n_teams) / len(b) for b in batch])
        se = shares.std(axis=0, ddof=1) / np.sqrt(n_batches)

        finals_counter = Counter()
        f_home = resolve(final["home"])
        f_away = resolve(final["away"])
        for a, b in zip(f_home, f_away):
            finals_counter[tuple(sorted((int(a), int(b))))] += 1

        group_of = {t: g for g, names in self.cfg["groups"].items() for t in names}
        teams_out = []
        for idx, team in enumerate(self.teams):
            cp = float(reach["champion"][idx] / n_sims)
            teams_out.append(
                {
                    "team": team,
                    "group": group_of[team],
                    "elo": float(self.elos[idx]),
                    **{stage: float(reach[stage][idx] / n_sims) for stage in STAGES},
                    "third_place": float(np.mean(third == idx)),
                    "exp_points": float(points[:, idx].mean()),
                    "champion_mc_se": float(se[idx]),
                    "champion_ci95": [max(0.0, cp - 1.96 * float(se[idx])), min(1.0, cp + 1.96 * float(se[idx]))],
                    "group_positions": [
                        float(np.mean(pos[group_of[team]][k] == idx)) for k in range(4)
                    ],
                }
            )
        teams_out.sort(key=lambda t: -t["champion"])

        finals_out = [
            {"teams": [self.teams[a], self.teams[b]], "prob": c / n_sims}
            for (a, b), c in finals_counter.most_common(8)
        ]
        fixtures_out = [
            {
                "group": group_of[self.teams[i]],
                "home": self.teams[i],
                "away": self.teams[j],
                "probs": self.P[i, j].tolist(),
            }
            for i, j in self.group_fixtures
        ]
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "tournament": self.cfg["name"],
            "n_sims": n_sims,
            "teams": teams_out,
            "finals": finals_out,
            "group_fixtures": fixtures_out,
        }

    # ------------------------------------------- epistemic uncertainty layer

    def run_with_posterior_uncertainty(
        self, n_sims: int = 10_000, posterior_draws: int = 8, sims_per_draw: int = 2_000, seed: int = 7
    ) -> dict:
        """Headline run + re-simulation under Bayesian posterior parameter draws."""
        result = self.run(n_sims=n_sims, seed=seed)
        baseline_p = self.P
        champion_draws = []
        for d in range(posterior_draws):
            sampled = self.bundle.bayesian.sample_posterior(seed=seed + 100 + d)
            p_draw = self._build_outcome_matrix(bayes_model=sampled)
            r = self.run(n_sims=sims_per_draw, seed=seed + 1000 + d, outcome_matrix=p_draw)
            champion_draws.append({t["team"]: t["champion"] for t in r["teams"]})
            log.info("posterior draw %d/%d complete", d + 1, posterior_draws)
        self.P = baseline_p

        for t in result["teams"]:
            vals = np.array([d.get(t["team"], 0.0) for d in champion_draws])
            t["champion_param_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            t["champion_param_range"] = [float(vals.min()), float(vals.max())]
        result["posterior_draws"] = posterior_draws
        result["sims_per_draw"] = sims_per_draw
        return result
