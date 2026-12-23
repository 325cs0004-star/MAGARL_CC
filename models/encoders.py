"""Graph encoders, all implemented natively in PyTorch.

Every encoder shares the same input format, the same non-linearity, the same
dropout and the same graph-pooling head, so `encoder_type` is the only variable.

All encoders take dense tensors:
    x         [B, N, F]
    adj       [B, N, N]  float 0/1, symmetric, no self-loops
    edge_attr [B, N, N, Fe]
and return (node_emb [B, N, H], graph_emb [B, H]).

Only the GAT consumes `edge_attr`; GCN/GraphSAGE ignore it by construction,
which is exactly the ablation the comparison wants to isolate.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODERS = ("mlp", "gcn", "graphsage", "gat")


class GatedPool(nn.Module):
    """Attention-gated pooling, shared by every encoder."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Linear(hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_emb: torch.Tensor, alive: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.gate(node_emb).squeeze(-1)  # [B,N]
        if alive is not None:
            logits = logits.masked_fill(alive <= 0.5, -1e9)
        weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
        return self.norm((weights * node_emb).sum(dim=1))


class MLPLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, **_: object):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class GCNLayer(nn.Module):
    """Symmetric-normalised graph convolution: D^-1/2 (A+I) D^-1/2 X W."""

    def __init__(self, in_dim: int, out_dim: int, **_: object):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        eye = torch.eye(n, device=x.device, dtype=x.dtype).unsqueeze(0)
        a = adj + eye
        deg = a.sum(dim=-1).clamp(min=1e-8).pow(-0.5)
        a_norm = deg.unsqueeze(-1) * a * deg.unsqueeze(1)
        return torch.bmm(a_norm, self.lin(x))


class SAGELayer(nn.Module):
    """GraphSAGE with mean aggregation over neighbours plus a self term."""

    def __init__(self, in_dim: int, out_dim: int, **_: object):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        neigh = torch.bmm(adj, x) / deg
        return self.self_lin(x) + self.neigh_lin(neigh)


class GATLayer(nn.Module):
    """Edge-aware multi-head graph attention.

    Attention is restricted to real links (plus self-loops); edge features enter
    as an additive per-head bias on the attention logits, so bandwidth, latency,
    packet loss and predicted link lifetime all shape the message weights.
    """

    def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if out_dim % heads:
            raise ValueError(f"out_dim {out_dim} must be divisible by heads {heads}")
        self.heads = heads
        self.head_dim = out_dim // heads
        self.out_dim = out_dim
        self.q = nn.Linear(in_dim, out_dim)
        self.k = nn.Linear(in_dim, out_dim)
        self.v = nn.Linear(in_dim, out_dim)
        self.edge_bias = nn.Linear(edge_dim, heads)
        self.proj = nn.Linear(out_dim, out_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, adj: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.q(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,N,N]
        bias = self.edge_bias(edge_attr).permute(0, 3, 1, 2)                      # [B,H,N,N]
        logits = logits + bias

        eye = torch.eye(n, device=x.device, dtype=torch.bool).unsqueeze(0)
        connected = (adj > 0.5) | eye
        logits = logits.masked_fill(~connected.unsqueeze(1), float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        attn = torch.nan_to_num(attn)
        self.last_attention = attn.detach()
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, n, self.out_dim)
        return self.proj(out)


LAYERS = {"mlp": MLPLayer, "gcn": GCNLayer, "graphsage": SAGELayer, "gat": GATLayer}


class GraphEncoder(nn.Module):
    def __init__(
        self,
        node_dim: int,
        service_dim: int,
        hidden_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        encoder_type: str = "gat",
        edge_dim: int = 4,
    ):
        super().__init__()
        if encoder_type not in LAYERS:
            raise ValueError(f"unknown encoder_type {encoder_type!r}, expected one of {ENCODERS}")
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        in_dim = int(node_dim) + int(service_dim)
        cls = LAYERS[encoder_type]

        mods = []
        for i in range(int(layers)):
            d_in = in_dim if i == 0 else self.hidden_dim
            mods.append(cls(d_in, self.hidden_dim, edge_dim=edge_dim, heads=heads, dropout=dropout))
        self.layers = nn.ModuleList(mods)
        self.norms = nn.ModuleList([nn.LayerNorm(self.hidden_dim) for _ in range(int(layers))])
        self.drop = nn.Dropout(dropout)
        self.act = nn.ELU()
        self.pool = GatedPool(self.hidden_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        service_features: torch.Tensor,
        adj: torch.Tensor,
        edge_attr: torch.Tensor,
        alive: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = node_features.shape
        svc = service_features.unsqueeze(1).expand(b, n, service_features.shape[-1])
        h = torch.cat([node_features, svc], dim=-1)
        for layer, norm in zip(self.layers, self.norms):
            h = self.drop(self.act(norm(layer(h, adj, edge_attr))))
        return h, self.pool(h, alive)

    def attention(self) -> torch.Tensor | None:
        if self.encoder_type != "gat":
            return None
        return getattr(self.layers[-1], "last_attention", None)
