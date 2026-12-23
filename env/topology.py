"""Mobility-aware topology builder.

Links form by distance, with a range that depends on whether each endpoint is
fixed infrastructure or a mobile node.  Every link carries a predicted
*link expiration time* (LET) computed from the relative velocity of its
endpoints -- this is what makes the topology "mobility-aware" rather than just
"rebuilt periodically", and it is the signal the reward uses to pay for
placements that survive their task's holding time.

LET for a pair with relative position dr and relative velocity dv inside range R
is the positive root of |dr + dv*t| = R:

    a t^2 + 2 b t + c = 0,  a = |dv|^2, b = dr.dv, c = |dr|^2 - R^2
    t = (-b + sqrt(b^2 - a c)) / a          (a > 0)
    t = inf                                 (a == 0, pair not separating)
"""
from __future__ import annotations

import heapq
from typing import Dict, List, Tuple

import numpy as np

INF_LET = 1e6
C_MPS = 299_792_458.0


class MobilityAwareTopology:
    def __init__(self, cfg, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        t = cfg.topology
        self.r_ss = float(t.static_static_range_m)
        self.r_ms = float(t.mobile_static_range_m)
        self.r_mm = float(t.mobile_mobile_range_m)
        self.max_neighbors = int(t.max_neighbors)
        self.margin = float(t.link_margin_m)
        # Link quality as a function of normalised distance.  These are exposed
        # because they set the operating point of the whole benchmark: if a hop
        # is too expensive, multi-hop placement becomes infeasible and every
        # policy is forced onto the single reachable node, which makes the
        # comparison unable to distinguish any two models.
        self.bw_base = float(getattr(t, "bandwidth_base", 1.0))
        self.bw_slope = float(getattr(t, "bandwidth_slope", 0.50))
        self.lat_base = float(getattr(t, "latency_base", 0.010))
        self.lat_slope = float(getattr(t, "latency_slope", 0.140))
        self.loss_slope = float(getattr(t, "packet_loss_slope", 0.25))
        # Radio abstraction. ``legacy`` reproduces the original distance-only
        # curves. ``log_distance`` uses a shadowed large-scale link budget, then
        # derives the existing four edge attributes from SNR. Keeping the edge
        # interface unchanged avoids turning a propagation-model experiment into
        # an architecture change.
        self.radio_model = str(getattr(t, "radio_model", "legacy")).strip().lower()
        if self.radio_model not in {"legacy", "log_distance"}:
            raise ValueError("topology.radio_model must be 'legacy' or 'log_distance'")
        self.fc_hz = float(getattr(t, "carrier_frequency_hz", 2.4e9))
        self.tx_power_dbm = float(getattr(t, "tx_power_dbm", 20.0))
        self.antenna_gain_db = float(getattr(t, "combined_antenna_gain_db", 0.0))
        self.d0_m = float(getattr(t, "reference_distance_m", 1.0))
        self.path_loss_exponent = float(getattr(t, "path_loss_exponent", 3.0))
        self.shadowing_std_db = float(getattr(t, "shadowing_std_db", 4.0))
        self.channel_bw_hz = float(getattr(t, "channel_bandwidth_hz", 20.0e6))
        self.noise_figure_db = float(getattr(t, "noise_figure_db", 7.0))
        self.min_snr_db = float(getattr(t, "min_snr_db", 0.0))
        self.capacity_reference_bps = float(getattr(t, "capacity_reference_bps", 100.0e6))
        self.phy_efficiency = float(getattr(t, "phy_efficiency", 1.0))
        self.outage_spectral_efficiency = float(getattr(t, "outage_spectral_efficiency", 1.0))
        self.payload_bits = float(getattr(t, "payload_bits", 1.0e6))
        self.max_packet_loss = float(getattr(t, "max_packet_loss", 0.95))
        if self.radio_model == "log_distance":
            positive = {
                "carrier_frequency_hz": self.fc_hz,
                "reference_distance_m": self.d0_m,
                "path_loss_exponent": self.path_loss_exponent,
                "channel_bandwidth_hz": self.channel_bw_hz,
                "capacity_reference_bps": self.capacity_reference_bps,
                "phy_efficiency": self.phy_efficiency,
                "payload_bits": self.payload_bits,
            }
            bad = [name for name, value in positive.items() if value <= 0.0]
            if bad:
                raise ValueError("positive radio parameters required: " + ", ".join(bad))
            if self.shadowing_std_db < 0.0:
                raise ValueError("topology.shadowing_std_db must be non-negative")
            if self.outage_spectral_efficiency < 0.0:
                raise ValueError("topology.outage_spectral_efficiency must be non-negative")
            if not 0.0 <= self.max_packet_loss <= 1.0:
                raise ValueError("topology.max_packet_loss must be in [0, 1]")
        self.reference_path_loss_db = 20.0 * np.log10(4.0 * np.pi * self.d0_m * self.fc_hz / C_MPS)
        self.noise_power_dbm = (-174.0 + 10.0 * np.log10(self.channel_bw_hz)
                                + self.noise_figure_db)
        # Link formation model.  Both are position-based, so links form and break
        # as nodes move -- which is the whole point of a mobile topology.  A
        # degree-based generator (Barabasi-Albert, Erdos-Renyi) cannot be used
        # here: its edges ignore position, so mobility would be decorative and
        # link expiration time meaningless.  Structural variety comes from node
        # *placement* instead (see data/episodes.py).
        self.link_model = str(getattr(t, "link_model", "disk"))
        self.waxman_alpha = float(getattr(t, "waxman_alpha", 0.4))
        self.waxman_beta = float(getattr(t, "waxman_beta", 0.1))
        self._pair_u: np.ndarray | None = None
        self._pair_shadow_db: np.ndarray | None = None
        # Diagnostics aligned with the edge rows returned by the last build.
        self.last_path_loss_db = np.zeros(0, dtype=np.float32)
        self.last_snr_db = np.zeros(0, dtype=np.float32)
        self.last_radio_outage_rate = 0.0

    # ------------------------------------------------------------------ build
    def range_matrix(self, is_mobile: np.ndarray) -> np.ndarray:
        m = is_mobile.astype(bool)
        both_mobile = m[:, None] & m[None, :]
        both_static = (~m)[:, None] & (~m)[None, :]
        rng_mat = np.full((m.size, m.size), self.r_ms, dtype=np.float64)
        rng_mat[both_mobile] = self.r_mm
        rng_mat[both_static] = self.r_ss
        return rng_mat

    def reset_pairs(self, n: int, rng: np.random.Generator) -> None:
        """Fix one uniform draw per node pair for the episode.

        Waxman link formation is probabilistic.  Re-drawing it at every rebuild
        would make links flicker at random, destroying both LET and any notion of
        a link "breaking because a node moved".  Freezing the draw means a link
        forms or fails purely as a function of distance, so movement drives the
        topology deterministically.
        """
        u = rng.random((n, n))
        self._pair_u = np.minimum(u, u.T)
        # One symmetric shadowing draw per unordered pair and episode. Freezing
        # it prevents artificial link flicker and gives every policy the same
        # channel realization. Mirror one triangle rather than combining two
        # draws, which would distort the Gaussian distribution.
        shadow = np.zeros((n, n), dtype=np.float64)
        tri = np.triu_indices(n, 1)
        vals = rng.normal(0.0, self.shadowing_std_db, size=tri[0].size)
        shadow[tri] = vals
        shadow[(tri[1], tri[0])] = vals
        self._pair_shadow_db = shadow

    def _radio_state(
        self, dist: np.ndarray, range_cap: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return path loss, SNR and the safe availability radius per pair."""
        n = dist.shape[0]
        if self._pair_shadow_db is None or self._pair_shadow_db.shape != (n, n):
            self.reset_pairs(n, self.rng)
        shadow = self._pair_shadow_db
        d = np.maximum(dist, self.d0_m)
        path_loss_db = (self.reference_path_loss_db
                        + 10.0 * self.path_loss_exponent * np.log10(d / self.d0_m)
                        + shadow)
        received_dbm = self.tx_power_dbm + self.antenna_gain_db - path_loss_db
        snr_db = received_dbm - self.noise_power_dbm

        max_loss_db = (self.tx_power_dbm + self.antenna_gain_db
                       - self.noise_power_dbm - self.min_snr_db)
        exponent = (max_loss_db - self.reference_path_loss_db - shadow) \
                   / (10.0 * self.path_loss_exponent)
        snr_radius = self.d0_m * np.power(10.0, np.clip(exponent, -12.0, 12.0))
        safe_radius = np.maximum(0.0, np.minimum(range_cap, snr_radius) - self.margin)
        return path_loss_db, snr_db, safe_radius

    def build(
        self,
        positions: np.ndarray,
        velocity: np.ndarray,
        is_mobile: np.ndarray,
        failed: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (edge_index [2,E], edge_attr [E,4]).

        edge_attr = [bandwidth, latency, packet_loss, let_norm]; edges are
        undirected and stored in both directions. In log-distance mode all four
        attributes are derived from the same physical link budget.
        """
        n = positions.shape[0]
        alive = ~failed.astype(bool)
        diff = positions[:, None, :] - positions[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        rng_mat = self.range_matrix(is_mobile)

        if self.radio_model == "log_distance":
            path_loss_all, snr_all, availability_range = self._radio_state(dist, rng_mat)
            distance_candidate = ((dist <= np.maximum(rng_mat - self.margin, 0.0))
                                  & alive[:, None] & alive[None, :])
            np.fill_diagonal(distance_candidate, False)
            radio_ok = ((dist <= availability_range) & (snr_all >= self.min_snr_db)
                        & alive[:, None] & alive[None, :])
            np.fill_diagonal(radio_ok, False)
            candidates = int(distance_candidate.sum())
            self.last_radio_outage_rate = (1.0 - float(radio_ok.sum()) / candidates
                                           if candidates else 0.0)
        else:
            path_loss_all = snr_all = None
            availability_range = np.maximum(rng_mat - self.margin, 0.0)
            radio_ok = ((dist <= availability_range)
                        & alive[:, None] & alive[None, :])
            np.fill_diagonal(radio_ok, False)
            self.last_radio_outage_rate = 0.0

        if self.link_model == "waxman":
            # P(u,v) = alpha * exp(-d / (beta * L)); still capped by radio range,
            # so a link needs both a favourable draw and physical reachability.
            L = float(np.max(rng_mat))
            prob = self.waxman_alpha * np.exp(-dist / max(self.waxman_beta * L, 1e-9))
            if self._pair_u is None or self._pair_u.shape[0] != n:
                self.reset_pairs(n, self.rng)
            if self.radio_model == "legacy":
                # Preserve the archive's original Waxman cutoff exactly.
                adj = ((self._pair_u < prob) & (dist <= rng_mat)
                       & alive[:, None] & alive[None, :])
            else:
                adj = (self._pair_u < prob) & radio_ok
        else:  # "disk": hard unit-disk threshold
            adj = radio_ok
        np.fill_diagonal(adj, False)

        # Degree cap: keep the closest `max_neighbors` per node, symmetrised.
        if self.max_neighbors > 0:
            keep = np.zeros_like(adj)
            masked = np.where(adj, dist, np.inf)
            order = np.argsort(masked, axis=1)[:, : self.max_neighbors]
            rows = np.repeat(np.arange(n), order.shape[1])
            cols = order.reshape(-1)
            valid = np.isfinite(masked[rows, cols])
            keep[rows[valid], cols[valid]] = True
            adj = keep | keep.T
            adj &= alive[:, None] & alive[None, :]
            np.fill_diagonal(adj, False)

        src, dst = np.where(adj)
        if src.size == 0:
            self.last_path_loss_db = np.zeros(0, dtype=np.float32)
            self.last_snr_db = np.zeros(0, dtype=np.float32)
            return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)

        d = dist[src, dst]
        if self.radio_model == "log_distance":
            path_loss = path_loss_all[src, dst]
            snr_db = snr_all[src, dst]
            snr_linear = np.power(10.0, np.clip(snr_db, -30.0, 60.0) / 10.0)
            capacity_bps = (self.phy_efficiency * self.channel_bw_hz
                            * np.log2(1.0 + snr_linear))
            bandwidth = np.clip(capacity_bps / self.capacity_reference_bps, 0.0, 1.0)
            threshold = np.power(2.0, self.outage_spectral_efficiency) - 1.0
            packet_loss = np.clip(1.0 - np.exp(-threshold / np.maximum(snr_linear, 1e-12)),
                                  0.0, self.max_packet_loss)
            # Expected stop-and-wait service time under independent retries. It
            # makes packet loss affect routing without sampling policy-dependent
            # random drops, preserving paired evaluation.
            success = np.maximum(1.0 - packet_loss, 1e-6)
            latency = np.clip(self.lat_base + d / C_MPS
                              + self.payload_bits / np.maximum(capacity_bps * success, 1.0),
                              0.001, 1.0)
            r = availability_range[src, dst]
            self.last_path_loss_db = path_loss.astype(np.float32)
            self.last_snr_db = snr_db.astype(np.float32)
        else:
            r = rng_mat[src, dst]
            ratio = np.clip(d / np.maximum(r, 1e-9), 0.0, 1.0)
            bandwidth = np.clip(self.bw_base - self.bw_slope * ratio, 0.05, 1.0)
            latency = np.clip(self.lat_base + self.lat_slope * ratio, 0.001, 1.0)
            packet_loss = np.clip(self.loss_slope * ratio ** 2, 0.0, 0.5)
            self.last_path_loss_db = np.full(src.shape, np.nan, dtype=np.float32)
            self.last_snr_db = np.full(src.shape, np.nan, dtype=np.float32)
        let = self.link_expiration(positions, velocity, src, dst, r)
        let_norm = np.clip(let / 60.0, 0.0, 1.0)  # 60 s horizon

        edge_index = np.stack([src, dst]).astype(np.int64)
        edge_attr = np.stack([bandwidth, latency, packet_loss, let_norm], axis=1).astype(np.float32)
        return edge_index, edge_attr

    # -------------------------------------------------------------------- LET
    @staticmethod
    def link_expiration(
        positions: np.ndarray, velocity: np.ndarray, src: np.ndarray, dst: np.ndarray, rng_pair: np.ndarray
    ) -> np.ndarray:
        dr = positions[dst] - positions[src]
        dv = velocity[dst] - velocity[src]
        a = np.einsum("ij,ij->i", dv, dv)
        b = np.einsum("ij,ij->i", dr, dv)
        c = np.einsum("ij,ij->i", dr, dr) - rng_pair ** 2
        out = np.full(src.shape, INF_LET, dtype=np.float64)
        moving = a > 1e-9
        if moving.any():
            disc = b[moving] ** 2 - a[moving] * c[moving]
            disc = np.maximum(disc, 0.0)
            t = (-b[moving] + np.sqrt(disc)) / a[moving]
            out[moving] = np.clip(t, 0.0, INF_LET)
        return out

    # ------------------------------------------------------------------ churn
    @staticmethod
    def churn(old_edges: np.ndarray, new_edges: np.ndarray) -> float:
        """Symmetric difference over union of the undirected edge sets."""
        def as_set(e: np.ndarray) -> set:
            if e.size == 0:
                return set()
            a = np.minimum(e[0], e[1])
            b = np.maximum(e[0], e[1])
            return set(zip(a.tolist(), b.tolist()))

        o, nw = as_set(old_edges), as_set(new_edges)
        union = o | nw
        if not union:
            return 0.0
        return float(len(o ^ nw) / len(union))


def adjacency_lists(edge_index: np.ndarray, edge_attr: np.ndarray, n: int) -> List[List[Tuple[int, int]]]:
    """Adjacency as `node -> [(neighbour, edge_row), ...]`."""
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for e in range(edge_index.shape[1]):
        i, j = int(edge_index[0, e]), int(edge_index[1, e])
        if 0 <= i < n and 0 <= j < n:
            adj[i].append((j, e))
    return adj


def widest_shortest_paths(
    source: int,
    adj: List[List[Tuple[int, int]]],
    edge_attr: np.ndarray,
    bw_req: float,
    n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dijkstra over latency, restricted to links meeting the bandwidth demand.

    Returns (path_latency[n], min_let[n], path_hops[n], path_success[n]).
    Path success is the product of (1 - packet_loss) over the selected route.
    Unreachable nodes get inf latency, zero LET, zero hops and zero success. One
    call per step gives the mask, prior and reward everything they need, so this
    is deliberately the only graph search here.

    Hop count is what makes revenue-to-cost accounting possible: the substrate
    spends bandwidth on every hop of a path, so a placement's cost exceeds its
    revenue exactly in proportion to the path length.
    """
    lat = np.full(n, np.inf, dtype=np.float64)
    let = np.zeros(n, dtype=np.float64)
    hops = np.zeros(n, dtype=np.float64)
    success = np.zeros(n, dtype=np.float64)
    if not (0 <= source < n):
        return lat, let, hops, success
    lat[source] = 0.0
    let[source] = INF_LET
    success[source] = 1.0
    visited = np.zeros(n, dtype=bool)
    pq: List[Tuple[float, int]] = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if visited[u]:
            continue
        visited[u] = True
        for v, e in adj[u]:
            if visited[v] or edge_attr[e, 0] < bw_req:
                continue
            nd = d + float(edge_attr[e, 1])
            if nd < lat[v]:
                lat[v] = nd
                # A path is only as durable as its shortest-lived link.
                let[v] = min(let[u], float(edge_attr[e, 3]) * 60.0)
                hops[v] = hops[u] + 1.0
                success[v] = success[u] * (1.0 - float(np.clip(edge_attr[e, 2], 0.0, 1.0)))
                heapq.heappush(pq, (nd, v))
    return lat, let, hops, success


def degrees(edge_index: np.ndarray, n: int) -> np.ndarray:
    deg = np.zeros(n, dtype=np.float32)
    if edge_index.size:
        np.add.at(deg, edge_index[0], 1.0)
    return deg
