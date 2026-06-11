"""GNN encoders + edge (match) classifier head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import GATLayer, GCNLayer, SAGELayer

EMBED_DIM = 32
HIDDEN_DIM = 64
N_PAIR_FEATURES = 4  # elo_diff/400, elo_expected, is_home_advantage, importance/5


class GNNEncoder(nn.Module):
    """Two message-passing layers -> per-team embedding."""

    def __init__(self, arch: str, in_dim: int, hidden: int = HIDDEN_DIM, out: int = EMBED_DIM) -> None:
        super().__init__()
        self.arch = arch
        if arch == "gcn":
            self.l1, self.l2 = GCNLayer(in_dim, hidden), GCNLayer(hidden, out)
        elif arch == "sage":
            self.l1, self.l2 = SAGELayer(in_dim, hidden), SAGELayer(hidden, out)
        elif arch == "gat":
            heads = 4
            self.l1 = GATLayer(in_dim, hidden // heads, heads=heads, concat=True)
            self.l2 = GATLayer(hidden, out, heads=heads, concat=False)
        else:
            raise ValueError(f"unknown arch {arch}")
        self.dropout = nn.Dropout(0.2)

    def forward(self, graph) -> torch.Tensor:
        h = F.relu(self.l1(graph.x, graph))
        h = self.dropout(h)
        return self.l2(h, graph)


class GNNMatchPredictor(nn.Module):
    """Encoder embeddings + pairwise MLP over (home, away) for W/D/L logits."""

    def __init__(self, arch: str, in_dim: int) -> None:
        super().__init__()
        self.encoder = GNNEncoder(arch, in_dim)
        self.head = nn.Sequential(
            nn.Linear(EMBED_DIM * 3 + N_PAIR_FEATURES, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    def forward(
        self, graph, home_idx: torch.Tensor, away_idx: torch.Tensor, pair_feats: torch.Tensor
    ) -> torch.Tensor:
        z = self.encoder(graph)
        zh, za = z[home_idx], z[away_idx]
        return self.head(torch.cat([zh, za, zh - za, pair_feats], dim=1))

    @torch.no_grad()
    def predict_from_embeddings(
        self, z_home: torch.Tensor, z_away: torch.Tensor, pair_feats: torch.Tensor
    ) -> torch.Tensor:
        logits = self.head(torch.cat([z_home, z_away, z_home - z_away, pair_feats], dim=1))
        return torch.softmax(logits, dim=1)
