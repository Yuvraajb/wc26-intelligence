"""Engine tests on a synthetic 48-team tournament (no trained models needed)."""

import json

import numpy as np
import pytest

from worldcup import config
from worldcup.simulation.engine import STAGES, TournamentSimulator


@pytest.fixture(scope="module")
def sim() -> TournamentSimulator:
    cfg = json.loads((config.CONFIGS_DIR / "worldcup_2026.json").read_text())
    s = TournamentSimulator.__new__(TournamentSimulator)
    s.bundle = None
    s.cfg = cfg
    s.letters = list(cfg["groups"].keys())
    s.teams = [t for g in cfg["groups"].values() for t in g]
    s.index = {t: i for i, t in enumerate(s.teams)}
    s.hosts = tuple(cfg["hosts"])
    n = len(s.teams)
    s.elos = np.linspace(2100, 1400, n)  # first-listed team strongest
    elo_exp = 1.0 / (1.0 + 10 ** (-(s.elos[:, None] - s.elos[None, :]) / 400.0))
    p_draw = 0.25
    s.P = np.stack([(1 - p_draw) * elo_exp, np.full((n, n), p_draw), (1 - p_draw) * (1 - elo_exp)], axis=2)
    s.W = s.P[:, :, 0] + 0.5 * s.P[:, :, 1]
    s.group_fixtures = s._make_group_fixtures()
    s.score_tables = {
        (i, j): [
            {"cum": np.array([1.0]), "gi": np.array([2]), "gj": np.array([0])},
            {"cum": np.array([1.0]), "gi": np.array([1]), "gj": np.array([1])},
            {"cum": np.array([1.0]), "gi": np.array([0]), "gj": np.array([1])},
        ]
        for i, j in s.group_fixtures
    }
    return s


@pytest.fixture(scope="module")
def result(sim):
    return sim.run(n_sims=600, seed=11)


def test_probability_conservation(result):
    teams = result["teams"]
    assert len(teams) == 48
    assert abs(sum(t["champion"] for t in teams) - 1.0) < 1e-9
    assert abs(sum(t["r32"] for t in teams) - 32.0) < 1e-9
    assert abs(sum(t["final"] for t in teams) - 2.0) < 1e-9


def test_reach_probabilities_monotonic(result):
    for t in result["teams"]:
        chain = [t[stage] for stage in STAGES]
        assert all(a >= b - 1e-12 for a, b in zip(chain, chain[1:])), (t["team"], chain)


def test_group_positions_distribution(result):
    for t in result["teams"]:
        assert abs(sum(t["group_positions"]) - 1.0) < 1e-9


def test_strength_ordering(result):
    # first team in config (highest synthetic Elo) should clearly outperform the last
    teams = {t["team"]: t for t in result["teams"]}
    first, last = "Mexico", "Panama"
    assert teams[first]["champion"] > teams[last]["champion"]
    assert teams[first]["exp_points"] > teams[last]["exp_points"]


def test_confidence_intervals(result):
    for t in result["teams"][:5]:
        lo, hi = t["champion_ci95"]
        assert 0.0 <= lo <= t["champion"] <= hi <= 1.0


def test_seed_reproducibility(sim):
    a = sim.run(n_sims=200, seed=5)
    b = sim.run(n_sims=200, seed=5)
    assert a["teams"][0]["champion"] == b["teams"][0]["champion"]
