"""Graph neural network layers implemented from scratch in PyTorch.

Dense-adjacency implementations of the three canonical message-passing
schemes. With ~300 national teams, dense math is faster and simpler than
sparse libraries — and shows the mechanics explicitly:

* GCN  (Kipf & Welling 2017): symmetric-normalized neighborhood smoothing.
* GraphSAGE (Hamilton et al. 2017): separate self/neighbor transforms with
  mean aggregation.
* GAT  (Veličković et al. 2018): multi-head additive attention with masked
  softmax over the adjacency structure.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, graph) -> torch.Tensor:
        return self.lin(graph.adj_norm @ x)


class SAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, graph) -> torch.Tensor:
        return self.lin_self(x) + self.lin_neigh(graph.adj_row @ x)


class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, concat: bool = True) -> None:
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.concat = concat
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, out_dim))
        self.a_dst = nn.Parameter(torch.empty(heads, out_dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.last_attention: torch.Tensor | None = None  # (N, N) head-averaged, for inspection

    def forward(self, x: torch.Tensor, graph) -> torch.Tensor:
        n = x.shape[0]
        h = self.W(x).view(n, self.heads, self.out_dim)  # (N, H, D)
        e_src = torch.einsum("nhd,hd->nh", h, self.a_src)  # (N, H)
        e_dst = torch.einsum("nhd,hd->nh", h, self.a_dst)
        # e[i, j, h] = leakyrelu(score of edge i<-j) for every pair
        e = F.leaky_relu(e_src.unsqueeze(1) + e_dst.unsqueeze(0), negative_slope=0.2)  # (N, N, H)
        mask = graph.adj_mask.unsqueeze(-1)
        e = e.masked_fill(~mask, float("-inf"))
        att = torch.softmax(e, dim=1)  # attend over neighbors j
        self.last_attention = att.mean(dim=-1).detach()
        out = torch.einsum("njh,jhd->nhd", att, h)  # (N, H, D)
        return out.reshape(n, -1) if self.concat else out.mean(dim=1)
