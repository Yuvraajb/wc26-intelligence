import numpy as np

from worldcup.models.bayesian import BayesianPoissonModel


def _fit(matches, frac=1.0):
    cut = matches["date"].quantile(frac) if frac < 1 else matches["date"].max()
    sub = matches[matches["date"] <= cut]
    return BayesianPoissonModel(window_years=30).fit(sub)


def test_probs_sum_to_one(matches):
    m = _fit(matches)
    p = m.predict_proba_match("TeamA", "TeamL")
    assert abs(p.sum() - 1) < 1e-6
    batch = m.predict_proba_batch(matches.tail(50))
    assert np.allclose(batch.sum(axis=1), 1, atol=1e-6)


def test_stronger_team_favoured(matches):
    m = _fit(matches)
    p = m.predict_proba_match("TeamA", "TeamL")  # A is much stronger
    assert p[0] > 0.5 > p[2]
    # recovered attack ratings should order with latent strength
    assert m.posterior_summary("TeamA")["attack"] > m.posterior_summary("TeamL")["attack"]


def test_posterior_narrows_with_data(matches):
    early = _fit(matches, frac=0.25)
    late = _fit(matches, frac=1.0)
    assert late.posterior_summary("TeamA")["attack_sd"] < early.posterior_summary("TeamA")["attack_sd"]


def test_home_advantage_positive(matches):
    m = _fit(matches)
    assert 0.05 < m.home_adv < 0.8  # synthetic truth is 0.3


def test_unseen_team_gets_prior(matches):
    m = _fit(matches)
    s = m.posterior_summary("Atlantis")
    assert s["attack"] == 0.0 and s["attack_sd"] == m.prior_sigma


def test_uncertainty_intervals_contain_mean(matches):
    m = _fit(matches)
    u = m.predict_with_uncertainty("TeamA", "TeamB")
    for k in range(3):
        assert u["ci_low"][k] <= u["probs"][k] + 0.05
        assert u["ci_high"][k] >= u["probs"][k] - 0.05


def test_sample_posterior_perturbs(matches):
    m = _fit(matches)
    clone = m.sample_posterior(seed=1)
    assert not np.allclose(clone.attack, m.attack)
    p = clone.predict_proba_match("TeamA", "TeamB")
    assert abs(p.sum() - 1) < 1e-6
