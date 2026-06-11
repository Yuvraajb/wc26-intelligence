"""International football as a graph: teams are nodes, matches are edges.

Edges aggregate every meeting between two teams inside the window, weighted by
recency (exponential decay) and tournament importance, so the adjacency
encodes *who actually plays whom and how much it matters* — confederation
structure emerges from topology rather than being hand-labelled.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import torch

from worldcup import config
from worldcup.data.features import FeatureBuilder

log = logging.getLogger(__name__)

NODE_FEATURES = ["elo", "goal_diff10", "win_rate10", "form_pts5", "log_matches"]


@dataclass
class TeamGraph:
    teams: list[str]
    team_index: dict[str, int]
    adj_norm: torch.Tensor  # GCN-normalized adjacency with self-loops
    adj_row: torch.Tensor  # row-normalized adjacency (for SAGE mean aggregation)
    adj_mask: torch.Tensor  # boolean adjacency incl. self-loops (for GAT masking)
    x: torch.Tensor  # standardized node features
    feat_mean: np.ndarray
    feat_std: np.ndarray
    edge_stats: pd.DataFrame  # per-pair: weight, matches (for export/inspection)
    communities: dict[str, int]


def node_feature_row(builder: FeatureBuilder, team: str) -> list[float]:
    ts = builder.teams.get(team)
    if ts is None or not ts.recent:
        return [config.ELO_BASE, 0.0, 0.33, 1.2, 0.0]
    rows = list(ts.recent)
    last5 = rows[-5:]
    return [
        ts.elo,
        float(np.mean([r[1] - r[2] for r in rows])),
        float(np.mean([1.0 if r[0] == 3 else 0.0 for r in rows])),
        float(np.mean([r[0] for r in last5])),
        math.log1p(ts.matches),
    ]


def build_team_graph(
    matches: pd.DataFrame,
    builder: FeatureBuilder,
    as_of: pd.Timestamp,
    window_years: float = 12.0,
    min_matches: int = 10,
    half_life_years: float = 4.0,
    feat_mean: np.ndarray | None = None,
    feat_std: np.ndarray | None = None,
) -> TeamGraph:
    window = matches[
        (matches["date"] <= as_of)
        & (matches["date"] > as_of - pd.Timedelta(days=365.25 * window_years))
    ]
    counts = pd.concat([window["home_team"], window["away_team"]]).value_counts()
    teams = sorted(counts[counts >= min_matches].index)
    index = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    age = (as_of - window["date"]).dt.days.to_numpy() / 365.25
    decay = np.exp(-age * math.log(2.0) / half_life_years)
    imp = window["importance_cat"].map(config.IMPORTANCE_ORD).to_numpy()
    w = decay * (1.0 + imp / 5.0)

    adj = np.zeros((n, n), dtype=np.float64)
    cnt = np.zeros((n, n), dtype=np.int32)
    hi = window["home_team"].map(index)
    ai = window["away_team"].map(index)
    valid = hi.notna() & ai.notna()
    for i, j, wm in zip(hi[valid].astype(int), ai[valid].astype(int), w[valid.to_numpy()]):
        adj[i, j] += wm
        adj[j, i] += wm
        cnt[i, j] += 1
        cnt[j, i] += 1

    # GCN symmetric normalization with self-loops
    a_loop = adj + np.eye(n)
    deg = a_loop.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    adj_norm = (a_loop * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    # row normalization (mean aggregation over weighted neighbours)
    row_sum = adj.sum(axis=1, keepdims=True)
    adj_row = np.divide(adj, np.where(row_sum == 0, 1.0, row_sum))

    feats = np.array([node_feature_row(builder, t) for t in teams], dtype=np.float64)
    if feat_mean is None:
        feat_mean = feats.mean(axis=0)
        feat_std = feats.std(axis=0) + 1e-9
    x = (feats - feat_mean) / feat_std

    g = nx.Graph()
    g.add_nodes_from(teams)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if cnt[i, j] > 0:
                g.add_edge(teams[i], teams[j], weight=adj[i, j])
                rows.append(
                    {"a": teams[i], "b": teams[j], "weight": float(adj[i, j]), "matches": int(cnt[i, j])}
                )
    comms = nx.community.greedy_modularity_communities(g, weight="weight")
    communities = {t: ci for ci, comm in enumerate(comms) for t in comm}

    log.info("graph as of %s: %d teams, %d edges, %d communities", as_of.date(), n, len(rows), len(comms))
    return TeamGraph(
        teams=teams,
        team_index=index,
        adj_norm=torch.tensor(adj_norm, dtype=torch.float32),
        adj_row=torch.tensor(adj_row, dtype=torch.float32),
        adj_mask=torch.tensor((a_loop > 0), dtype=torch.bool),
        x=torch.tensor(x, dtype=torch.float32),
        feat_mean=feat_mean,
        feat_std=feat_std,
        edge_stats=pd.DataFrame(rows),
        communities=communities,
    )
