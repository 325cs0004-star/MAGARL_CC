"""Mobility patterns.

Each mobile node is assigned one pattern at reset, sampled from the configured
mixture, so a single episode contains heterogeneous movement.  Every model
exposes a per-node velocity, which the topology builder needs to predict link
expiration time.

Patterns
--------
static                 fixed infrastructure, zero velocity
random_walk            re-draw heading each step, constant speed
random_waypoint        head to a waypoint, pause on arrival, pick a new one
gauss_markov           speed/heading correlated with the previous step (alpha)
reference_point_group  a group centre follows a waypoint; members orbit it
manhattan              axis-aligned movement on a street grid, turns at crossings
"""
from __future__ import annotations

import numpy as np

PATTERNS = (
    "static",
    "random_walk",
    "random_waypoint",
    "gauss_markov",
    "reference_point_group",
    "manhattan",
)


class MobilityModel:
    """Holds positions and velocities for every node."""

    def __init__(self, num_nodes: int, cfg, rng: np.random.Generator):
        self.n = int(num_nodes)
        self.cfg = cfg
        self.rng = rng
        self.area = float(cfg.network.area_size_m)
        self.dt = float(cfg.mobility.time_step_s)
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        n, rng = self.n, self.rng
        self.positions = rng.uniform(0.0, self.area, size=(n, 2))
        self.velocity = np.zeros((n, 2), dtype=np.float64)

        mobile_count = int(round(float(self.cfg.network.mobile_fraction) * n))
        mobile_ids = rng.choice(n, size=mobile_count, replace=False) if mobile_count else np.array([], dtype=int)
        self.is_mobile = np.zeros(n, dtype=bool)
        self.is_mobile[mobile_ids] = True

        # Pattern assignment: fixed nodes are always "static", mobile nodes draw
        # from the configured mixture (with "static" removed so a mobile node
        # actually moves).
        mix = dict(self.cfg.mobility.patterns)
        mix.pop("static", None)
        names = [k for k in mix if float(mix[k]) > 0.0]
        weights = np.array([float(mix[k]) for k in names], dtype=np.float64)
        weights = weights / weights.sum() if weights.sum() > 0 else None
        self.pattern = np.array(["static"] * n, dtype=object)
        if names and mobile_count:
            self.pattern[mobile_ids] = rng.choice(names, size=mobile_count, p=weights)

        lo, hi = float(self.cfg.network.min_speed_mps), float(self.cfg.network.max_speed_mps)
        self.speed = np.zeros(n)
        self.speed[mobile_ids] = rng.uniform(lo, hi, size=mobile_count)
        self.heading = rng.uniform(0.0, 2 * np.pi, size=n)

        # random_waypoint state
        self.waypoint = rng.uniform(0.0, self.area, size=(n, 2))
        self.pause_left = np.zeros(n, dtype=int)

        # gauss-markov state (mean speed/heading to revert towards)
        self.gm_mean_speed = self.speed.copy()
        self.gm_mean_heading = self.heading.copy()

        # reference-point group state
        g = max(1, int(self.cfg.mobility.group_count))
        self.group_id = rng.integers(0, g, size=n)
        self.group_centre = rng.uniform(0.0, self.area, size=(g, 2))
        self.group_waypoint = rng.uniform(0.0, self.area, size=(g, 2))
        self.group_speed = rng.uniform(lo, hi, size=g)

        # manhattan state: 0 = moving along x, 1 = moving along y
        self.mh_axis = rng.integers(0, 2, size=n)
        self.mh_sign = rng.choice([-1.0, 1.0], size=n)

    # ------------------------------------------------------------------- step
    def step(self, active: np.ndarray | None = None) -> float:
        """Advance one time step.  Returns mean displacement of moving nodes."""
        if active is None:
            active = np.ones(self.n, dtype=bool)
        moving = self.is_mobile & active
        prev = self.positions.copy()

        self._step_groups()
        for name in PATTERNS:
            idx = np.where(moving & (self.pattern == name))[0]
            if idx.size == 0:
                continue
            getattr(self, f"_move_{name}")(idx)

        self._apply_bounds()
        delta = self.positions - prev
        self.velocity = delta / max(self.dt, 1e-9)
        return float(np.linalg.norm(delta[moving], axis=1).mean()) if moving.any() else 0.0

    # --------------------------------------------------------------- patterns
    def _move_static(self, idx: np.ndarray) -> None:
        return

    def _move_random_walk(self, idx: np.ndarray) -> None:
        self.heading[idx] = self.rng.uniform(0.0, 2 * np.pi, size=idx.size)
        self._advance(idx, self.heading[idx], self.speed[idx])

    def _move_random_waypoint(self, idx: np.ndarray) -> None:
        paused = idx[self.pause_left[idx] > 0]
        self.pause_left[paused] -= 1
        active = idx[self.pause_left[idx] <= 0]
        if active.size == 0:
            return
        delta = self.waypoint[active] - self.positions[active]
        dist = np.linalg.norm(delta, axis=1)
        step = self.speed[active] * self.dt

        arrived = active[dist <= np.maximum(step, 1e-9)]
        if arrived.size:
            self.positions[arrived] = self.waypoint[arrived]
            self.waypoint[arrived] = self.rng.uniform(0.0, self.area, size=(arrived.size, 2))
            lo, hi = self.cfg.mobility.pause_steps
            self.pause_left[arrived] = self.rng.integers(int(lo), int(hi) + 1, size=arrived.size)

        going = active[dist > np.maximum(step, 1e-9)]
        if going.size:
            d = delta[dist > np.maximum(step, 1e-9)]
            unit = d / np.linalg.norm(d, axis=1, keepdims=True)
            self.positions[going] += unit * (self.speed[going] * self.dt)[:, None]
            self.heading[going] = np.arctan2(unit[:, 1], unit[:, 0])

    def _move_gauss_markov(self, idx: np.ndarray) -> None:
        a = float(self.cfg.mobility.gauss_markov_alpha)
        n = idx.size
        speed_noise = self.rng.normal(0.0, 1.0, size=n)
        head_noise = self.rng.normal(0.0, 1.0, size=n)
        lo, hi = float(self.cfg.network.min_speed_mps), float(self.cfg.network.max_speed_mps)
        sigma_s = 0.20 * (hi - lo)

        self.speed[idx] = (
            a * self.speed[idx]
            + (1 - a) * self.gm_mean_speed[idx]
            + np.sqrt(1 - a * a) * sigma_s * speed_noise
        )
        self.speed[idx] = np.clip(self.speed[idx], lo, hi)
        self.heading[idx] = (
            a * self.heading[idx]
            + (1 - a) * self.gm_mean_heading[idx]
            + np.sqrt(1 - a * a) * 0.4 * head_noise
        )
        self._advance(idx, self.heading[idx], self.speed[idx])

    def _step_groups(self) -> None:
        """Move each group's reference point along its own waypoint route."""
        delta = self.group_waypoint - self.group_centre
        dist = np.linalg.norm(delta, axis=1)
        step = self.group_speed * self.dt
        arrived = dist <= np.maximum(step, 1e-9)
        if arrived.any():
            self.group_centre[arrived] = self.group_waypoint[arrived]
            self.group_waypoint[arrived] = self.rng.uniform(0.0, self.area, size=(int(arrived.sum()), 2))
        going = ~arrived
        if going.any():
            d = delta[going]
            unit = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            self.group_centre[going] += unit * (self.group_speed[going] * self.dt)[:, None]
        self.group_centre = np.clip(self.group_centre, 0.0, self.area)

    def _move_reference_point_group(self, idx: np.ndarray) -> None:
        radius = float(self.cfg.mobility.group_radius_m)
        centres = self.group_centre[self.group_id[idx]]
        jitter = self.rng.normal(0.0, radius * 0.15, size=(idx.size, 2))
        target = centres + jitter
        delta = target - self.positions[idx]
        dist = np.linalg.norm(delta, axis=1, keepdims=True)
        unit = delta / np.maximum(dist, 1e-9)
        step = np.minimum(self.speed[idx] * self.dt, dist[:, 0])
        self.positions[idx] += unit * step[:, None]
        self.heading[idx] = np.arctan2(unit[:, 1], unit[:, 0])

    def _move_manhattan(self, idx: np.ndarray) -> None:
        block = float(self.cfg.mobility.manhattan_block_m)
        step = self.speed[idx] * self.dt
        axis = self.mh_axis[idx]
        sign = self.mh_sign[idx]
        move = np.zeros((idx.size, 2))
        move[np.arange(idx.size), axis] = sign * step
        self.positions[idx] += move

        # At a block boundary, either continue or turn onto the cross street.
        coord = self.positions[idx, axis]
        at_crossing = (coord % block) < step
        turn = at_crossing & (self.rng.random(idx.size) < 0.5)
        if turn.any():
            turning = idx[turn]
            self.mh_axis[turning] = 1 - self.mh_axis[turning]
            self.mh_sign[turning] = self.rng.choice([-1.0, 1.0], size=turning.size)
        self.heading[idx] = np.arctan2(move[:, 1], move[:, 0])

    # ---------------------------------------------------------------- helpers
    def _advance(self, idx: np.ndarray, heading: np.ndarray, speed: np.ndarray) -> None:
        self.positions[idx, 0] += np.cos(heading) * speed * self.dt
        self.positions[idx, 1] += np.sin(heading) * speed * self.dt

    def _apply_bounds(self) -> None:
        """Reflect off the area boundary rather than clamping, so nodes do not
        pile up along the edges and distort the topology."""
        for k in (0, 1):
            low = self.positions[:, k] < 0.0
            high = self.positions[:, k] > self.area
            self.positions[low, k] = -self.positions[low, k]
            self.positions[high, k] = 2 * self.area - self.positions[high, k]
            flip = low | high
            if flip.any():
                if k == 0:
                    self.heading[flip] = np.pi - self.heading[flip]
                else:
                    self.heading[flip] = -self.heading[flip]
                self.mh_sign[flip] *= -1.0
        self.positions = np.clip(self.positions, 0.0, self.area)

    # ------------------------------------------------------------------ stats
    def pattern_counts(self) -> dict[str, int]:
        return {p: int((self.pattern == p).sum()) for p in PATTERNS}

    def mean_speed(self) -> float:
        return float(self.speed[self.is_mobile].mean()) if self.is_mobile.any() else 0.0
