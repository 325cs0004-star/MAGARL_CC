"""Shared policy backbone: temporal memory, action heads, observation batching.

PPO and discrete SAC both build on `PolicyBackbone`, so the only difference
between "GAT+GRU+PPO" and the proposed "GAT+GRU+DSAC" is the learning rule.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn

from .encoders import GraphEncoder

TensorDict = Dict[str, torch.Tensor]


# --------------------------------------------------------------------- batching
def to_dense_graph(
    edge_index: np.ndarray, edge_attr: np.ndarray, n: int, edge_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sparse edges -> dense adjacency and dense edge-feature grid."""
    adj = np.zeros((n, n), dtype=np.float32)
    dense_attr = np.zeros((n, n, edge_dim), dtype=np.float32)
    if edge_index.size:
        src = np.clip(edge_index[0], 0, n - 1)
        dst = np.clip(edge_index[1], 0, n - 1)
        adj[src, dst] = 1.0
        dense_attr[src, dst] = edge_attr[:, :edge_dim]
    return adj, dense_attr


def encode_obs(obs: Dict[str, np.ndarray], edge_dim: int) -> Dict[str, np.ndarray]:
    """Compact, storable copy of one raw env observation.

    Edges stay **sparse** here on purpose.  A dense `[N,N,Fe]` grid is ~58 KB per
    observation at N=60, which is what made the original DSAC replay buffer cost
    gigabytes; densification is deferred to `collate`, where it happens once per
    minibatch instead of once per stored transition.
    """
    encoded = {
        "node_features": obs["node_features"].astype(np.float32),
        "edge_index": obs["edge_index"].astype(np.int32),
        "edge_attr": obs["edge_attr"][:, :edge_dim].astype(np.float32),
        "service_features": obs["service_features"].astype(np.float32),
        "action_mask": obs["action_mask"].astype(np.float32),
        "heuristic_prior": obs["heuristic_prior"].astype(np.float32),
    }
    if "clpp_features" in obs:
        encoded["clpp_features"] = obs["clpp_features"].astype(np.float64, copy=True)
    return encoded


def collate(encoded: Sequence[Dict[str, np.ndarray]], device: torch.device) -> TensorDict:
    """Stack encoded observations, densifying the graph for the batch."""
    n = encoded[0]["node_features"].shape[0]
    edge_dim = encoded[0]["edge_attr"].shape[-1]
    adj = np.zeros((len(encoded), n, n), dtype=np.float32)
    dense_attr = np.zeros((len(encoded), n, n, edge_dim), dtype=np.float32)
    for i, e in enumerate(encoded):
        a, d = to_dense_graph(e["edge_index"], e["edge_attr"], n, edge_dim)
        adj[i], dense_attr[i] = a, d

    out: TensorDict = {
        "adj": torch.as_tensor(adj, device=device),
        "edge_attr": torch.as_tensor(dense_attr, device=device),
    }
    for key in ("node_features", "service_features", "action_mask", "heuristic_prior"):
        out[key] = torch.as_tensor(
            np.stack([e[key] for e in encoded]), dtype=torch.float32, device=device
        )
    if any("clpp_features" in e for e in encoded):
        if not all("clpp_features" in e for e in encoded):
            raise ValueError("Mixed CLPP and legacy observations are not supported")
        out["clpp_features"] = torch.as_tensor(
            np.stack([e["clpp_features"] for e in encoded]), dtype=torch.float64, device=device)
    return out


# --------------------------------------------------------------------- temporal
class TemporalGRU(nn.Module):
    """GRU over a sliding window of graph embeddings."""

    def __init__(self, hidden_dim: int, layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gru = nn.GRU(
            hidden_dim, hidden_dim, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if history.dim() == 2:
            history = history.unsqueeze(1)
        out, _ = self.gru(history)
        return out[:, -1]


class HistoryBuffer:
    """Sliding window of *past* graph embeddings.

    Holds K-1 past entries; the current embedding is concatenated at call time so
    it keeps its gradient.  Storing only the past is what avoids the off-by-one
    in the original MAGARL loop, where writing the current embedding into the
    buffer *and* overwriting the last slot inside `forward` silently dropped the
    immediately preceding step from every window.
    """

    def __init__(self, length: int, hidden_dim: int):
        self.k = max(1, int(length))
        self.hidden_dim = int(hidden_dim)
        self.buf: Deque[np.ndarray] = deque(maxlen=max(1, self.k - 1))

    def reset(self) -> None:
        self.buf.clear()

    def window(self, current: np.ndarray) -> np.ndarray:
        """[K, H] window ending at `current`, left-padded by repeating the oldest."""
        past = list(self.buf)
        while len(past) < self.k - 1:
            past.insert(0, past[0].copy() if past else np.zeros(self.hidden_dim, dtype=np.float32))
        return np.stack(past + [current.astype(np.float32)], axis=0) if self.k > 1 else current[None, :]

    def push(self, emb: np.ndarray) -> None:
        if self.k > 1:
            self.buf.append(emb.astype(np.float32))


# ------------------------------------------------------------------------ heads
class MaskedActorHead(nn.Module):
    """Per-node selection logits plus one reject/defer logit."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.node_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.reject_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, graph_emb: torch.Tensor, node_emb: torch.Tensor) -> torch.Tensor:
        b, n, h = node_emb.shape
        g = graph_emb.unsqueeze(1).expand(b, n, h)
        node_logits = self.node_net(torch.cat([node_emb, g], dim=-1)).squeeze(-1)
        return torch.cat([node_logits, self.reject_net(graph_emb)], dim=-1)


class ValueHead(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, graph_emb: torch.Tensor) -> torch.Tensor:
        return self.net(graph_emb).squeeze(-1)


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mask invalid actions.

    `mask` is cloned before the reject slot is forced valid: the original
    implementation sliced and called `.float()` on an already-float tensor, which
    returns the *same* storage, so it wrote back into the caller's observation.
    """
    if mask is None:
        return logits
    m = mask[..., : logits.shape[-1]].clone().float()
    m[..., -1] = 1.0
    return logits.masked_fill(m <= 0.5, -1e9)


# --------------------------------------------------------------------- backbone
class PolicyBackbone(nn.Module):
    """Encoder (+ optional GRU) shared by every learned variant."""

    def __init__(self, cfg, node_dim: int, service_dim: int, edge_dim: int, spec):
        super().__init__()
        m = cfg.model
        self.spec = spec
        self.hidden_dim = int(m.hidden_dim)
        self.history_len = int(m.temporal_history_len)
        self.encoder = GraphEncoder(
            node_dim=node_dim,
            service_dim=service_dim,
            hidden_dim=self.hidden_dim,
            heads=int(m.gat_heads),
            layers=int(m.gat_layers),
            dropout=float(m.dropout),
            encoder_type=spec.encoder,
            edge_dim=edge_dim,
        )
        self.temporal = TemporalGRU(self.hidden_dim, int(m.temporal_layers), float(m.dropout)) if spec.temporal else None
        self.actor = MaskedActorHead(self.hidden_dim)

    def encode(self, obs: TensorDict, history: torch.Tensor | None = None):
        node_emb, graph_emb = self.encoder(
            obs["node_features"], obs["service_features"], obs["adj"], obs["edge_attr"], alive=None
        )
        if self.temporal is not None:
            if history is None:
                fused = self.temporal(graph_emb.unsqueeze(1))
            else:
                hist = history.clone()
                hist[:, -1, :] = graph_emb  # current step keeps its gradient
                fused = self.temporal(hist)
            graph_emb = fused
        return node_emb, graph_emb

    def logits(self, obs: TensorDict, history: torch.Tensor | None = None) -> torch.Tensor:
        node_emb, graph_emb = self.encode(obs, history)
        logits = self.actor(graph_emb, node_emb)
        if self.spec.prior_mode is not None and float(self.spec.prior_weight) != 0.0:
            prior = obs.get("heuristic_prior")
            if prior is not None and prior.shape[-1] == logits.shape[-1]:
                logits = logits + float(self.spec.prior_weight) * prior
        if self.spec.masking:
            logits = apply_action_mask(logits, obs.get("action_mask"))
        return logits

    def graph_embedding(self, obs: TensorDict) -> torch.Tensor:
        _, graph_emb = self.encoder(
            obs["node_features"], obs["service_features"], obs["adj"], obs["edge_attr"], alive=None
        )
        return graph_emb
