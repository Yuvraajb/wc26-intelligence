"""Full-batch training loop for the match-prediction GNNs."""

from __future__ import annotations

import copy
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .graph import NODE_FEATURES, TeamGraph
from .models import GNNMatchPredictor

log = logging.getLogger(__name__)

SEED = 42


def make_pair_tensors(df: pd.DataFrame, graph: TeamGraph):
    """Tensorize match rows whose teams are both present in the graph."""
    hi = df["home_team"].map(graph.team_index)
    ai = df["away_team"].map(graph.team_index)
    keep = (hi.notna() & ai.notna()).to_numpy()
    sub = df[keep]
    pair = np.stack(
        [
            sub["elo_diff"].to_numpy() / 400.0,
            sub["elo_expected_home"].to_numpy(),
            sub["is_home_advantage"].to_numpy(),
            sub["importance"].to_numpy() / 5.0,
        ],
        axis=1,
    )
    return (
        torch.tensor(hi[keep].to_numpy(dtype=np.int64)),
        torch.tensor(ai[keep].to_numpy(dtype=np.int64)),
        torch.tensor(pair, dtype=torch.float32),
        torch.tensor(sub["outcome"].to_numpy(dtype=np.int64)),
        keep,
    )


def train_match_gnn(
    arch: str,
    graph: TeamGraph,
    train_df: pd.DataFrame,
    val_frac: float = 0.1,
    epochs: int = 400,
    patience: int = 40,
    lr: float = 5e-3,
    weight_decay: float = 5e-4,
) -> tuple[GNNMatchPredictor, dict]:
    torch.manual_seed(SEED)
    hi, ai, pair, y, _ = make_pair_tensors(train_df, graph)
    cut = int(len(y) * (1 - val_frac))  # chronological validation split
    model = GNNMatchPredictor(arch, in_dim=len(NODE_FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_state, best_epoch, since_best = float("inf"), None, 0, 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(graph, hi[:cut], ai[:cut], pair[:cut])
        loss = F.cross_entropy(logits, y[:cut])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(F.cross_entropy(model(graph, hi[cut:], ai[cut:], pair[cut:]), y[cut:]))
        if val_loss < best_val - 1e-4:
            best_val, best_state, best_epoch, since_best = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    log.info("%s: best val logloss %.4f at epoch %d", arch, best_val, best_epoch)
    return model, {"arch": arch, "val_log_loss": best_val, "best_epoch": best_epoch}


@torch.no_grad()
def predict_match_gnn(model: GNNMatchPredictor, graph: TeamGraph, df: pd.DataFrame) -> np.ndarray:
    """W/D/L probabilities; teams missing from the graph get a zero embedding."""
    model.eval()
    z = model.encoder(graph)
    zeros = torch.zeros(1, z.shape[1])
    z_ext = torch.cat([z, zeros], dim=0)
    fallback = len(graph.teams)
    hi = df["home_team"].map(graph.team_index).fillna(fallback).astype(int).to_numpy()
    ai = df["away_team"].map(graph.team_index).fillna(fallback).astype(int).to_numpy()
    pair = torch.tensor(
        np.stack(
            [
                df["elo_diff"].to_numpy() / 400.0,
                df["elo_expected_home"].to_numpy(),
                df["is_home_advantage"].to_numpy(),
                df["importance"].to_numpy() / 5.0,
            ],
            axis=1,
        ),
        dtype=torch.float32,
    )
    probs = model.predict_from_embeddings(z_ext[hi], z_ext[ai], pair)
    return probs.numpy()


@torch.no_grad()
def team_embeddings(model: GNNMatchPredictor, graph: TeamGraph) -> np.ndarray:
    model.eval()
    return model.encoder(graph).numpy()


@torch.no_grad()
def gat_influences(model: GNNMatchPredictor, graph: TeamGraph, top_k: int = 8) -> dict[str, list]:
    """Which teams a GAT encoder attends to, per team (layer-1 attention)."""
    if model.encoder.arch != "gat":
        return {}
    model.encoder(graph)  # populate last_attention
    att = model.encoder.l1.last_attention  # (N, N), rows attend over columns
    out: dict[str, list] = {}
    for i, team in enumerate(graph.teams):
        row = att[i].clone()
        row[i] = 0.0  # drop self-attention for readability
        vals, idx = torch.topk(row, k=min(top_k, len(graph.teams) - 1))
        out[team] = [
            {"team": graph.teams[j], "attention": float(v)} for v, j in zip(vals, idx) if v > 0
        ]
    return out
