"""API integration tests — need the trained production bundle."""

import numpy as np
import pytest

from worldcup import config

pytestmark = pytest.mark.integration

if not (config.ARTIFACTS_DIR / "model_bundle.joblib").exists():
    pytest.skip("model bundle not trained", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from worldcup.api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_teams_ranked():
    r = client.get("/api/teams", params={"limit": 5})
    assert r.status_code == 200
    teams = r.json()["teams"]
    assert len(teams) == 5
    assert teams[0]["elo"] >= teams[1]["elo"]


def test_team_detail():
    r = client.get("/api/teams/Spain")
    assert r.status_code == 200
    body = r.json()
    assert body["bayesian"]["attack"] is not None
    assert client.get("/api/teams/Narnia").status_code == 404


def test_predict():
    r = client.post("/api/predict", json={"home_team": "Argentina", "away_team": "France"})
    assert r.status_code == 200
    body = r.json()
    assert abs(sum(body["ensemble"]) - 1) < 1e-6
    assert set(body["per_model"]) == {"xgb", "lgbm", "catboost", "bayesian", "gnn"}
    assert len(body["shap"]) == len(config.FEATURE_COLUMNS)
    assert len(body["score_grid"]) == 7
    lo, hi = body["bayesian_ci"]["ci_low"], body["bayesian_ci"]["ci_high"]
    assert all(a <= b for a, b in zip(lo, hi))


def test_predict_unknown_team():
    r = client.post("/api/predict", json={"home_team": "Narnia", "away_team": "France"})
    assert r.status_code == 404


def test_simulation_latest_and_run():
    r = client.get("/api/simulation/latest")
    assert r.status_code == 200
    assert len(r.json()["teams"]) == 48
    r = client.post("/api/simulation/run", json={"n_sims": 300})
    assert r.status_code == 200
    probs = np.array([t["champion"] for t in r.json()["teams"]])
    assert abs(probs.sum() - 1) < 1e-9


def test_insight_endpoints():
    for path in (
        "/api/models/metrics",
        "/api/models/calibration",
        "/api/shap/global",
        "/api/graph",
        "/api/embeddings",
        "/api/influence",
        "/api/bayesian/posteriors",
        "/api/bayesian/updates",
    ):
        assert client.get(path).status_code == 200, path


def test_prometheus_metrics():
    client.get("/health")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "api_requests_total" in r.text
