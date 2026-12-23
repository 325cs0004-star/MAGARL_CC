"""Baselines in their own, published form: none of MAGARL's enhancements is
applied to them.

Each function here reads only what the published method reads: free node resources and the
substrate graph (links and their bandwidth, delay and loss). None of MAGARL's cross-layer terms
(route or link lifetime, recovery age, route delay or loss to the request's source) is
used.

* NodeRank (Cheng et al., ACM SIGCOMM CCR 41(2), 2011): H(u) = CPU(u) x sum of the bandwidth of the
  links adjacent to u; the rank is the stationary vector of a random walk that jumps to node u with
  probability proportional to H(u) and moves to a neighbour u of v with probability proportional to
  H(u) among v's neighbours (jump 0.15, forward 0.85), iterated from H / sum H.
* Greedy node mapping (Yu et al., ACM SIGCOMM CCR 38(2), 2008): the node with the largest
  H(u) = CPU(u) x adjacent bandwidth.
* Topology attributes of Cao et al. (IEEE IoT-J 2025, Intell-Per-IoT) and of RL-IoT (Yao et al.
  2018): degree, strength, closeness/farness, link interference, node resource sum and the products
  the paper lists per service class.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

# node feature columns (env.iot_env._node_features)
CPU, STORAGE, DELAY = 0, 1, 2
# edge feature columns (env.topology): bandwidth (normalised rate), latency, loss, LET
E_BW, E_LAT, E_LOSS = 0, 1, 2

JUMP, FORWARD = 0.15, 0.85


def adjacent_bandwidth(edge_index: np.ndarray, edge_attr: np.ndarray, n: int) -> np.ndarray:
    """Sum of the bandwidth of the links adjacent to each node (edges are stored both ways)."""
    out = np.zeros(n)
    if edge_index is not None and np.size(edge_index):
        np.add.at(out, np.asarray(edge_index[0], dtype=int), np.asarray(edge_attr[:, E_BW], dtype=float))
    return out


def resource_bandwidth_product(node_features: np.ndarray, edge_index: np.ndarray,
                               edge_attr: np.ndarray) -> np.ndarray:
    """H(u) = free CPU(u) x adjacent bandwidth(u), the resource measure of Yu 2008 and Cheng 2011."""
    x = np.asarray(node_features, dtype=float)
    cpu = np.maximum(x[:, CPU], 0.0)
    return cpu * adjacent_bandwidth(edge_index, edge_attr, x.shape[0])


def _adjacency(edge_index: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=bool)
    if edge_index is not None and np.size(edge_index):
        a[np.asarray(edge_index[0], dtype=int), np.asarray(edge_index[1], dtype=int)] = True
    np.fill_diagonal(a, False)
    return a


def noderank(node_features: np.ndarray, edge_index: np.ndarray, edge_attr: np.ndarray,
             tol: float = 1e-6, max_iter: int = 200) -> np.ndarray:
    """NodeRank of every node (Cheng et al. 2011), a probability vector."""
    h = resource_bandwidth_product(node_features, edge_index, edge_attr)
    n = h.size
    total = float(h.sum())
    if n == 0:
        return h
    if total <= 1e-12:
        return np.full(n, 1.0 / n)
    jump = h / total
    a = _adjacency(edge_index, n)
    weights = a * h[None, :]                       # row v: H(u) of each neighbour u of v
    row = weights.sum(axis=1)
    moves = row > 1e-12                            # nodes that can move to a neighbour
    trans = np.zeros((n, n))
    trans[moves] = weights[moves] / row[moves, None]
    rank = jump.copy()
    for _ in range(max_iter):
        stuck = float(rank[~moves].sum())          # no neighbour to move to: jump instead
        new = (JUMP * jump * float(rank.sum()) + FORWARD * np.einsum("v,vu->u", rank, trans)
               + FORWARD * stuck * jump)
        new /= max(float(new.sum()), 1e-12)
        done = float(np.abs(new - rank).sum()) < tol
        rank = new
        if done:
            break
    return rank


def hop_distances(edge_index: np.ndarray, n: int) -> np.ndarray:
    """All-pairs hop distance (inf where unreachable), by breadth-first expansion."""
    a = _adjacency(edge_index, n).astype(np.int32)
    dist = np.full((n, n), np.inf)
    reached = np.eye(n, dtype=bool)
    np.fill_diagonal(dist, 0.0)
    frontier = reached.copy()
    d = 0
    while frontier.any():
        d += 1
        nxt = np.einsum("sv,vu->su", frontier.astype(np.int32), a) > 0
        nxt &= ~reached
        dist[nxt] = float(d)
        reached |= nxt
        frontier = nxt
    return dist


def topology_attributes(node_features: np.ndarray, edge_index: np.ndarray,
                        edge_attr: np.ndarray) -> Dict[str, np.ndarray]:
    """Node attributes named in Cao et al. (2025), Sec. IV, computed on the current substrate.

    The paper does not repeat their formulas (it cites the authors' earlier work); the standard
    network-science definitions are used: degree = neighbour count; strength = sum of adjacent link
    weights (bandwidth); closeness = (reachable nodes - 1) / sum of hop distances; farness = mean hop
    distance to the reachable nodes; link interference = mean loss of the adjacent links (the radio
    model here has no interference term, so the loss caused by the noise-limited channel stands in
    for it); node resource sum = free CPU + free storage; node delay = processing delay.
    """
    x = np.asarray(node_features, dtype=float)
    n = x.shape[0]
    degree = _adjacency(edge_index, n).sum(axis=1).astype(float)
    strength = adjacent_bandwidth(edge_index, edge_attr, n)
    dist = hop_distances(edge_index, n)
    finite = np.where(np.isfinite(dist), dist, 0.0)
    reach = np.isfinite(dist).sum(axis=1) - 1.0
    total = finite.sum(axis=1)
    closeness = np.where(total > 0, reach / np.maximum(total, 1e-12), 0.0)
    farness = np.where(reach > 0, total / np.maximum(reach, 1.0), float(n))
    loss_sum = np.zeros(n); lat_sum = np.zeros(n)
    if edge_index is not None and np.size(edge_index):
        src = np.asarray(edge_index[0], dtype=int)
        np.add.at(loss_sum, src, np.asarray(edge_attr[:, E_LOSS], dtype=float))
        np.add.at(lat_sum, src, np.asarray(edge_attr[:, E_LAT], dtype=float))
    inter = np.where(degree > 0, loss_sum / np.maximum(degree, 1.0), 1.0)
    link_delay = np.where(degree > 0, lat_sum / np.maximum(degree, 1.0), 1.0)
    sum_node = np.maximum(x[:, CPU], 0.0) + np.maximum(x[:, STORAGE], 0.0)
    return {
        "Degree": degree, "Stre": strength, "Close": closeness, "Inter": inter,
        "SumNode": sum_node, "ProdNode": sum_node * degree, "LinkSum": strength,
        "ProdLink": sum_node * strength, "Far": farness, "ProdFar": x[:, DELAY] * farness,
        "ProdInter": link_delay * inter, "CPU": np.maximum(x[:, CPU], 0.0),
    }


# Attribute sets per service class, Cao et al. (2025) Sec. IV-A; RL-IoT keeps one fixed set
# (Yao et al. 2018: CPU, degree, adjacent bandwidth and distance).
CAO_SETS = {
    "multi_connectivity": ("Degree", "Stre", "Close", "Inter"),
    "high_resource": ("SumNode", "ProdNode", "LinkSum", "ProdLink"),
    "low_delay": ("Far", "ProdFar", "Inter", "ProdInter"),
    "other": ("SumNode", "Degree", "LinkSum", "Far"),
}
RL_IOT_SET = ("CPU", "Degree", "LinkSum", "Far")


def normalise(v: np.ndarray) -> np.ndarray:
    """Min-max over the nodes, as the paper normalises each attribute; constant -> 0.5."""
    v = np.asarray(v, dtype=float)
    lo, hi = float(np.min(v)), float(np.max(v))
    return np.full_like(v, 0.5) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


def attribute_matrix(names, attrs: Dict[str, np.ndarray]) -> np.ndarray:
    """The paper's attribute matrix: one row per node, one normalised column per attribute."""
    return np.stack([normalise(attrs[k]) for k in names], axis=1).astype(np.float32)
