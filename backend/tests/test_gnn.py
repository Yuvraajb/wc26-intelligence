import numpy as np
import pandas as pd

from worldcup.data.features import build_features, replay_builder
from worldcup.gnn.graph import build_team_graph
from worldcup.gnn.train import predict_match_gnn, team_embeddings, train_match_gnn


def test_graph_and_all_archs_train(matches):
    cut = pd.Timestamp("2008-01-01")
    builder = replay_builder(matches[matches["date"] < cut])
    graph = build_team_graph(
        matches[matches["date"] < cut], builder, as_of=cut, window_years=30, min_matches=5
    )
    assert len(graph.teams) == 12
    assert np.allclose(graph.adj_norm, graph.adj_norm.T, atol=1e-5)

    feats, _ = build_features(matches)
    train_df = feats[feats["date"] < cut]
    test_df = feats[feats["date"] >= cut]
    for arch in ("gcn", "sage", "gat"):
        model, info = train_match_gnn(arch, graph, train_df, epochs=25, patience=10)
        assert info["val_log_loss"] < 1.6
        probs = predict_match_gnn(model, graph, test_df)
        assert probs.shape == (len(test_df), 3)
        assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)
    z = team_embeddings(model, graph)
    assert z.shape == (12, 32)


def test_unknown_team_fallback(matches):
    cut = pd.Timestamp("2008-01-01")
    builder = replay_builder(matches[matches["date"] < cut])
    graph = build_team_graph(
        matches[matches["date"] < cut], builder, as_of=cut, window_years=30, min_matches=5
    )
    feats, _ = build_features(matches)
    model, _ = train_match_gnn("gcn", graph, feats[feats["date"] < cut], epochs=5, patience=5)
    rogue = feats.tail(3).copy()
    rogue["home_team"] = "Narnia"
    probs = predict_match_gnn(model, graph, rogue)
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-5)
