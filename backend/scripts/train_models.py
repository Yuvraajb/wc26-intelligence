"""Stage 2 pipeline: train, tune, stack, explain, and export every model.

Temporal protocol (no shuffled CV anywhere):

    core window   1994 .. 2019      base models fit
    meta window   2019 .. 2023      stacking meta-learner fit on base probs
    test window   2023 .. today     honest holdout for every reported metric

After evaluation, base models are refit on all data ("production" bundle) for
the live simulator/API; quoted metrics always come from the frozen holdout.
"""

from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from worldcup import config
from worldcup.bundle import ProductionBundle
from worldcup.data.features import replay_builder
from worldcup.ensemble.stacking import StackingEnsemble
from worldcup.gnn.graph import build_team_graph
from worldcup.gnn.train import gat_influences, predict_match_gnn, team_embeddings, train_match_gnn
from worldcup.logging_conf import setup_logging
from worldcup.mlops import tracking
from worldcup.models import baseline, evaluation, trees
from worldcup.models.bayesian import BayesianPoissonModel, posterior_evolution

log = logging.getLogger("train_models")

CORE_END = "2019-01-01"
GNN_TRAIN_START = "2010-01-01"
N_TUNE_TRIALS = 15


def save_json(name: str, payload) -> None:
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.ARTIFACTS_DIR / name).write_text(json.dumps(payload, indent=2))
    log.info("wrote artifacts/%s", name)


def main() -> None:  # noqa: PLR0915 - orchestration script
    t0 = time.time()
    features = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    matches = pd.read_parquet(config.PROCESSED_DIR / "matches_clean.parquet")
    builder_full = joblib.load(config.ARTIFACTS_DIR / "feature_builder.joblib")

    test_start = pd.Timestamp(config.TEST_START)
    core_end = pd.Timestamp(CORE_END)
    train = features[features["date"] < test_start]
    test = features[features["date"] >= test_start]
    X_train, y_train = baseline.feature_matrix(train), train["outcome"].to_numpy()
    X_test, y_test = baseline.feature_matrix(test), test["outcome"].to_numpy()
    log.info("train %d rows (%s..%s), test %d rows", len(train), train["date"].min().date(),
             train["date"].max().date(), len(test))

    metrics: dict[str, dict] = {}
    probas_test: dict[str, np.ndarray] = {}

    def record(name: str, proba: np.ndarray, params: dict | None = None) -> None:
        m = evaluation.evaluate(y_test, proba)
        metrics[name] = m
        probas_test[name] = proba
        with tracking.run(name, params=params) as mlf:
            tracking.log_metrics(mlf, m, prefix="test_")
        log.info("%-10s acc %.4f  logloss %.4f  brier %.4f  ece %.4f", name, *m.values())

    # ------------------------------------------------------------- baselines
    elo_model = baseline.EloBaseline().fit(X_train, y_train)
    record("elo", elo_model.predict_proba(X_test))

    logreg = baseline.make_logreg().fit(X_train, y_train)
    record("logreg", logreg.predict_proba(X_test))

    rf = trees.make_random_forest().fit(X_train, y_train)
    record("rf", rf.predict_proba(X_test))

    # ------------------------------------------------ tuned gradient boosting
    log.info("tuning xgboost (%d trials)...", N_TUNE_TRIALS)
    xgb_params = trees.tune_xgb(X_train, y_train, n_trials=N_TUNE_TRIALS)
    xgb_model = trees.make_xgb(**xgb_params).fit(X_train, y_train)
    record("xgb", xgb_model.predict_proba(X_test), params=xgb_params)

    log.info("tuning lightgbm (%d trials)...", N_TUNE_TRIALS)
    lgbm_params = trees.tune_lgbm(X_train, y_train, n_trials=N_TUNE_TRIALS)
    lgbm_model = trees.make_lgbm(**lgbm_params).fit(X_train, y_train)
    record("lgbm", lgbm_model.predict_proba(X_test), params=lgbm_params)

    cat_model = trees.make_catboost().fit(X_train, y_train)
    record("catboost", cat_model.predict_proba(X_test))

    # --------------------------------------------------------------- bayesian
    bayes_test = BayesianPoissonModel().fit(
        matches[matches["date"] < test_start], as_of=test_start - pd.Timedelta(days=1)
    )
    record("bayesian", bayes_test.predict_proba_batch(test))

    # -------------------------------------------------------------------- gnn
    builder_train = replay_builder(matches[matches["date"] < test_start])
    graph_train = build_team_graph(
        matches[matches["date"] < test_start], builder_train, as_of=test_start - pd.Timedelta(days=1)
    )
    gnn_train_df = train[train["date"] >= pd.Timestamp(GNN_TRAIN_START)]
    gnn_models, gnn_val = {}, {}
    for arch in ("gcn", "sage", "gat"):
        model, info = train_match_gnn(arch, graph_train, gnn_train_df)
        gnn_models[arch] = model
        gnn_val[arch] = info
        record(f"gnn_{arch}", predict_match_gnn(model, graph_train, test), params={"arch": arch})
    best_arch = min(gnn_val, key=lambda a: gnn_val[a]["val_log_loss"])
    log.info("best GNN arch by validation: %s", best_arch)
    probas_test["gnn"] = probas_test[f"gnn_{best_arch}"]

    # --------------------------------------------------------------- stacking
    core = train[train["date"] < core_end]
    meta_w = train[train["date"] >= core_end]
    X_core, y_core = baseline.feature_matrix(core), core["outcome"].to_numpy()
    X_meta = baseline.feature_matrix(meta_w)

    log.info("stacking: core %d rows, meta window %d rows", len(core), len(meta_w))
    meta_probas = {
        "xgb": trees.make_xgb(**xgb_params).fit(X_core, y_core).predict_proba(X_meta),
        "lgbm": trees.make_lgbm(**lgbm_params).fit(X_core, y_core).predict_proba(X_meta),
        "catboost": trees.make_catboost().fit(X_core, y_core).predict_proba(X_meta),
        "bayesian": BayesianPoissonModel()
        .fit(matches[matches["date"] < core_end], as_of=core_end - pd.Timedelta(days=1))
        .predict_proba_batch(meta_w),
    }
    builder_core = replay_builder(matches[matches["date"] < core_end])
    graph_core = build_team_graph(
        matches[matches["date"] < core_end], builder_core, as_of=core_end - pd.Timedelta(days=1)
    )
    gnn_core, _ = train_match_gnn(
        best_arch, graph_core, core[core["date"] >= pd.Timestamp("2004-01-01")]
    )
    meta_probas["gnn"] = predict_match_gnn(gnn_core, graph_core, meta_w)

    ensemble = StackingEnsemble().fit(
        meta_probas, X_meta["elo_expected_home"].to_numpy(), meta_w["outcome"].to_numpy()
    )
    ens_test = ensemble.predict_proba(
        {k: probas_test[k] for k in ("xgb", "lgbm", "catboost", "bayesian", "gnn")},
        X_test["elo_expected_home"].to_numpy(),
    )
    record("ensemble", ens_test)
    stack_weights = ensemble.weights_summary()
    log.info("meta-model trust: %s", {k: round(v, 3) for k, v in stack_weights.items()})

    # ------------------------------------------------------------ calibration
    calibration = {
        name: evaluation.calibration_curves(y_test, probas_test[name])
        for name in ("elo", "xgb", "bayesian", "ensemble")
    }
    save_json("calibration.json", calibration)

    # ------------------------------------------------------------------- shap
    log.info("computing SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    sample = X_test.sample(min(1500, len(X_test)), random_state=42)
    sv = explainer.shap_values(sample)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv  # (n, feat, class)
    mean_abs = np.abs(sv).mean(axis=0)  # (feat, class)
    shap_global = {
        "features": config.FEATURE_COLUMNS,
        "classes": config.CLASSES,
        "mean_abs": mean_abs.tolist(),
        "overall": mean_abs.mean(axis=1).tolist(),
    }
    top_idx = np.argsort(mean_abs.mean(axis=1))[::-1][:8]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sample), size=min(300, len(sample)), replace=False)
    shap_global["dependence"] = {
        config.FEATURE_COLUMNS[i]: {
            "values": sample.iloc[pick, i].tolist(),
            "shap_home_win": sv[pick, i, 0].tolist(),
        }
        for i in top_idx
    }
    # team-specific importance over the holdout
    team_imp = {}
    sample_teams = test.loc[sample.index, "home_team"]
    for team, grp in sample_teams.groupby(sample_teams):
        if len(grp) < 15:
            continue
        rows = sample.index.get_indexer(grp.index)
        imp = np.abs(sv[rows]).mean(axis=(0, 2))
        order = np.argsort(imp)[::-1][:6]
        team_imp[team] = [
            {"feature": config.FEATURE_COLUMNS[i], "importance": float(imp[i])} for i in order
        ]
    shap_global["team_importance"] = team_imp
    save_json("shap_summary.json", shap_global)

    # -------------------------------------------------------- production refit
    log.info("refitting production models on all data...")
    X_all, y_all = baseline.feature_matrix(features), features["outcome"].to_numpy()
    prod_models = {
        "xgb": trees.make_xgb(**xgb_params).fit(X_all, y_all),
        "lgbm": trees.make_lgbm(**lgbm_params).fit(X_all, y_all),
        "catboost": trees.make_catboost().fit(X_all, y_all),
    }
    bayes_prod = BayesianPoissonModel().fit(matches, warm_start=bayes_test)
    graph_full = build_team_graph(
        matches,
        builder_full,
        as_of=matches["date"].max(),
        feat_mean=graph_train.feat_mean,
        feat_std=graph_train.feat_std,
    )
    best_gnn = gnn_models[best_arch]

    # ------------------------------------------------- embeddings + graph viz
    log.info("exporting embeddings and graph...")
    z = team_embeddings(best_gnn, graph_full)
    coords = {"pca": PCA(n_components=2, random_state=42).fit_transform(z)}
    coords["tsne"] = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(z)
    try:
        from umap import UMAP

        coords["umap"] = UMAP(n_components=2, random_state=42).fit_transform(z)
    except Exception as err:  # pragma: no cover - optional dep
        log.warning("umap unavailable: %s", err)
    elo_lookup = {t: ts.elo for t, ts in builder_full.teams.items()}
    save_json(
        "embeddings.json",
        {
            "teams": [
                {
                    "team": t,
                    "elo": elo_lookup.get(t, config.ELO_BASE),
                    "community": graph_full.communities.get(t, -1),
                    **{m: [float(c[i][0]), float(c[i][1])] for m, c in coords.items()},
                }
                for i, t in enumerate(graph_full.teams)
            ],
            "methods": list(coords.keys()),
            "gnn_arch": best_arch,
        },
    )

    edges = graph_full.edge_stats.nlargest(4000, "weight")
    deg = pd.concat([graph_full.edge_stats["a"], graph_full.edge_stats["b"]]).value_counts()
    save_json(
        "graph.json",
        {
            "nodes": [
                {
                    "id": t,
                    "elo": elo_lookup.get(t, config.ELO_BASE),
                    "community": graph_full.communities.get(t, -1),
                    "degree": int(deg.get(t, 0)),
                }
                for t in graph_full.teams
            ],
            "links": [
                {"source": r.a, "target": r.b, "weight": round(r.weight, 3), "matches": r.matches}
                for r in edges.itertuples(index=False)
            ],
        },
    )

    influences = gat_influences(gnn_models["gat"], graph_full)
    save_json("influence.json", influences)

    # ------------------------------------------------------ bayesian exports
    log.info("bayesian posterior evolution (sequential updating demo)...")
    rankings = builder_full.rankings()
    focal = rankings.head(4)["team"].tolist()
    save_json(
        "bayesian_updates.json",
        {team: posterior_evolution(matches, team, n_steps=8) for team in focal},
    )
    save_json(
        "bayesian_posteriors.json",
        sorted(
            (bayes_prod.posterior_summary(t) for t in bayes_prod.teams),
            key=lambda s: -s["strength"],
        ),
    )

    # ----------------------------------------------------------- final exports
    save_json(
        "metrics.json",
        {
            "models": metrics,
            "stacking_weights": stack_weights,
            "gnn_validation": gnn_val,
            "best_gnn_arch": best_arch,
            "tuned_params": {"xgb": xgb_params, "lgbm": lgbm_params},
            "splits": {
                "train_rows": len(train),
                "test_rows": len(test),
                "core_end": CORE_END,
                "test_start": config.TEST_START,
                "data_through": str(features["date"].max().date()),
            },
        },
    )

    bundle = ProductionBundle(
        feature_builder=builder_full,
        models=prod_models,
        bayesian=bayes_prod,
        gnn_model=best_gnn,
        graph=graph_full,
        ensemble=ensemble,
        test_metrics=metrics,
    )
    joblib.dump(bundle, config.ARTIFACTS_DIR / "model_bundle.joblib")
    log.info("saved production bundle")

    tracking.register_ensemble(ensemble, metrics["ensemble"])
    log.info("stage 2 complete in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    setup_logging()
    main()
