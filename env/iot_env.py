"""Mobility-aware IoT/edge allocation environment, driven by a dataset episode.

This environment does not invent an
episode. It **replays** an `EpisodeSpec` produced by `data/episodes.py` — same
topology, same request sequence, same failure schedule for every model. Two
policies therefore solve an identical problem, and a difference in their scores
cannot come from one having drawn an easier world.

Every live server that meets a request's conditions is offered.

Observation dict:
    node_features    [N, 12]   ([N, 13] only with observation.v4_node_width, verification only)
    edge_index       [2, E]
    edge_attr        [E, 4]
    service_features [15]
    action_mask      [N+1]
    heuristic_prior  [N+1]
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from data.episodes import EpisodeSpec, RequestSpec
from .mobility import MobilityModel
from .topology import (
    INF_LET,
    MobilityAwareTopology,
    adjacency_lists,
    degrees,
    widest_shortest_paths,
)

NODE_FEATURE_DIM = 12      # per-server state columns
EDGE_FEATURE_DIM = 4
SERVICE_FEATURE_DIM = 15   # +2: hour-of-day sin/cos
# Own configuration (17 Nov 2026): columns zeroed in a baseline's "basic" observation.
BASIC_ZERO_NODE = [9, 11]              # recovery age, route lifetime
BASIC_ZERO_EDGE = [3]                  # link lifetime
BASIC_ZERO_SERVICE = [7, 11, 12, 13, 14]   # handoff flag, remaining, outage, hour sin/cos
LET_HORIZON = 60.0


@dataclass
class Task:
    tid: int
    node: int
    cpu: float
    storage: float
    bw: float
    delay_req: float
    conn_req: float
    priority: float
    duration: int
    remaining: int
    source: int
    is_handoff: bool = False
    hops: int = 0
    evicted_at: int = -1


@dataclass
class Request:
    cpu: float
    storage: float
    bw: float
    delay_req: float
    conn_req: float
    priority: float
    duration: int
    source: int
    is_handoff: bool = False
    remaining: int = 0
    outage: int = 0
    task: Optional[Task] = None

    @classmethod
    def from_spec(cls, s: RequestSpec) -> "Request":
        return cls(cpu=s.cpu, storage=s.storage, bw=s.bw, delay_req=s.delay_req,
                   conn_req=s.conn_req, priority=s.priority, duration=s.duration,
                   source=s.source, remaining=s.duration)

    def vector(self, area: float, positions: np.ndarray, is_mobile: np.ndarray) -> np.ndarray:
        src = int(np.clip(self.source, 0, positions.shape[0] - 1))
        return np.array([
            self.cpu, self.storage, self.bw, self.delay_req, self.conn_req, self.priority,
            min(self.duration / 30.0, 1.0), 1.0 if self.is_handoff else 0.0,
            positions[src, 0] / area, positions[src, 1] / area,
            1.0 if is_mobile[src] else 0.0,
            min(self.remaining / 30.0, 1.0), min(self.outage / 10.0, 1.0),
        ], dtype=np.float32)


class EpisodeIoTEnv:
    """Replays a dataset episode. `episodes` is cycled in order, never sampled,
    so an evaluation over K episodes covers exactly the same K for every model."""

    def __init__(self, cfg, episodes: Sequence[EpisodeSpec], seed: int = 0,
                 prior_mode: str = "node_ranking",
                 relief: str = "all", obs_profile: str = "magarl"):
        if not episodes:
            raise ValueError("EpisodeIoTEnv needs at least one episode")
        if not hasattr(episodes[0], "regional"):
            raise ValueError(
                "this dataset predates the `regional` failure field — rebuild it:\n"
                "    python scripts/build_dataset.py"
            )
        self.cfg = cfg
        self.episodes = list(episodes)
        self.prior_mode = prior_mode
        # Own configuration . The re-offer of evicted tasks (failover and
        # mobility relief) and MAGARL's cross-layer observation are the MAGARL's own provisions; a
        # baseline in its own configuration runs without them, in the same world (same episodes,
        # mobility, arrivals and failure events).
        #   relief:      "all" = every evicted task is re-offered (MAGARL); "mobility" = only tasks
        #                whose route broke (AlwaysMigrate's own rule); "none" = evicted tasks are lost
        #   obs_profile: "magarl" = full observation; "basic" = MAGARL's cross-layer columns zeroed
        if relief not in ("all", "mobility", "none"):
            raise ValueError(f"relief must be all, mobility or none, got {relief!r}")
        if obs_profile not in ("magarl", "basic"):
            raise ValueError(f"obs_profile must be magarl or basic, got {obs_profile!r}")
        obs_cfg = cfg.get("observation", {}) if isinstance(cfg, dict) else {}
        self._v4_width = bool(obs_cfg.get("v4_node_width", False)) if isinstance(obs_cfg, dict) else False
        self.relief = relief
        self.obs_profile = obs_profile
        self.fix_handoff_lifecycle = bool(getattr(cfg.env, "fix_handoff_lifecycle", False))
        self.area = float(cfg.network.area_size_m)
        self.rng = np.random.default_rng(int(seed))
        self._cursor = -1
        self.reset()

    # ------------------------------------------------------------------ reset
    def reset(self, episode_index: int | None = None) -> Dict[str, np.ndarray]:
        self._cursor = (self._cursor + 1) % len(self.episodes) if episode_index is None else int(episode_index)
        ep = self.episodes[self._cursor % len(self.episodes)]
        self.ep = ep
        self.n = ep.num_nodes
        self.num_actions = self.n + 1
        self.reject_action = self.n
        self.t = 0
        self._next_tid = 0

        self.cap_cpu = ep.cap_cpu.copy()
        self.cap_storage = ep.cap_storage.copy()
        # Background load is held permanently: `cap_*` stays the physical size of
        # the node, while `free_*_ceiling` is what this episode may ever use. A
        # task releasing its resources returns to the ceiling, not to full.
        load = float(np.clip(getattr(self.cfg.env, "initial_load", 0.0), 0.0, 0.999))
        self.free_cpu_ceiling = self.cap_cpu * (1.0 - load)
        self.free_storage_ceiling = self.cap_storage * (1.0 - load)
        self.cpu = self.free_cpu_ceiling.copy()
        self.storage = self.free_storage_ceiling.copy()
        self.proc_delay = ep.proc_delay.copy()
        self.energy = ep.energy.copy()
        self.reliability = ep.reliability.copy()
        self.failed = np.zeros(self.n, dtype=bool)
        self.recovery_age = np.zeros(self.n, dtype=np.int32)

        # Mobility replays the episode's starting state; movement itself is
        # stochastic but seeded per episode, so it is identical across models.
        self.mobility = MobilityModel(self.n, self.cfg, np.random.default_rng(ep.seed))
        self.mobility.positions = ep.positions.copy()
        self.mobility.is_mobile = ep.is_mobile.copy()
        self.mobility.pattern = np.array(ep.patterns, dtype=object)
        # `speed` (singular) is the attribute MobilityModel actually integrates.
        # Assigning `speeds` here created a second, unread attribute, so nodes
        # moved at re-sampled speeds drawn from a different mobile subset than
        # `ep.is_mobile` -- leaving ~5 nodes per episode flagged mobile with zero
        # velocity, and the speed observation disagreeing with the motion.
        self.mobility.speed = ep.speeds.copy()
        self.mobility.heading = ep.headings.copy()
        # Gauss-Markov reverts towards these means; MobilityModel.reset() copied
        # them from its own draw, so they must be refreshed after the override.
        self.mobility.gm_mean_speed = self.mobility.speed.copy()
        self.mobility.gm_mean_heading = self.mobility.heading.copy()
        self.mobility.velocity = np.zeros((self.n, 2))

        self.topology = MobilityAwareTopology(self.cfg, np.random.default_rng(ep.seed + 1))
        self.topology.reset_pairs(self.n, np.random.default_rng(ep.seed + 2))
        self.edge_index, self.edge_attr = self.topology.build(
            self.mobility.positions, self.mobility.velocity, self.mobility.is_mobile, self.failed)

        self.tasks: Dict[int, Task] = {}
        self.handoff_queue: Deque[Task] = deque()
        self.last_churn = 0.0
        self.last_displacement = 0.0
        self.last_rebuild_failure_triggered = False
        self.gained_links: set = set()
        self.stats = {"handoff_requests": 0, "handoff_success": 0, "handoff_dropped": 0,
                      "tasks_completed": 0, "recovery_allocations": 0, "recoveries": 0, "failures": 0,
                      "expired_in_queue": 0,
                      # Served-ratio accounting (3 Nov 2026). Counters only: nothing here
                      # feeds the reward, the observation or any decision.
                      "new_arrivals": 0, "displaced_arrivals": 0, "new_admitted": 0,
                      "tasks_served": 0, "queue_expired": 0,
                      # own configuration: evicted tasks lost because relief is off for this policy
                      "auto_dropped": 0}
        self._auto_drop_cost = 0.0
        self._auto_dropped_now = 0
        self._pending_drop_charge: List[Task] = []
        oc = getattr(self.cfg, "own_config", None)
        # Whether a task lost at eviction (relief off) is charged in the score:
        # false = the reward prices decisions only, as a queue expiry is free for MAGARL.
        self._charge_lost = bool(getattr(oc, "charge_lost_evictions", False)) if oc is not None else False
        self.last_sla_rate = 0.0
        self.last_wireless_sla_rate = 0.0

        self.request = Request.from_spec(ep.requests[0])
        self.has_request = self._arrives(0)
        self.stats["new_arrivals"] = int(self.has_request)
        obs_cfg = getattr(self.cfg, "observation", None)
        self._delay = max(0, int(getattr(obs_cfg, "delay_steps", 0) or 0))
        self._delay_mask = bool(getattr(obs_cfg, "delay_mask", False))
        o = getattr(self.cfg, "orchestrator", None)
        self._orch_on = bool(o is not None and o.enabled)
        self._backup_on = bool(self._orch_on and o.backup)
        self._backup_delay = max(0, int(getattr(o, "backup_delay_steps", 0) or 0)) if self._orch_on else 0
        self._backup_pol = None
        # One history deep enough for whichever view reaches furthest back.
        self._obs_history: Deque[Dict[str, np.ndarray]] = deque(
            maxlen=max(self._delay, self._backup_delay) + 1)
        self.orch_down = False
        self.stats_orch = {"down_steps": 0, "backup_placements": 0}
        self._refresh_paths()
        return self._observe()

    # --------------------------------------------------------------- diurnal
    def _arrives(self, step: int) -> bool:
        a = getattr(self.ep, "arrivals", None)
        if a is None or not len(a):
            return True
        return bool(a[min(step, len(a) - 1)])

    def hour(self) -> float:
        total = len(self.ep.requests)
        return self.ep.hour_at(min(self.t, total - 1), total)

    def is_night(self) -> bool:
        d = getattr(self.cfg, "diurnal", None)
        if d is None or not bool(d.enabled):
            return False
        h, a, b = self.hour(), float(d.night_start), float(d.night_end)
        return h >= a or h < b if a > b else a <= h < b

    # -------------------------------------------------------------- requests
    def _next_request(self) -> Request:
        if self.fix_handoff_lifecycle and self.t >= len(self.ep.requests):
            # The terminal observation requires request features, but there is
            # no next decision and the queue must not record another request.
            return Request.from_spec(self.ep.requests[-1])
        while self.handoff_queue:
            task = self.handoff_queue.popleft()
            if task.tid not in self.tasks:
                continue
            self.stats["handoff_requests"] += 1
            waited = max(0, self.t - task.evicted_at) if task.evicted_at >= 0 else 0
            return Request(cpu=task.cpu, storage=task.storage, bw=task.bw,
                           delay_req=task.delay_req, conn_req=task.conn_req,
                           priority=task.priority, duration=task.duration,
                           source=task.source, is_handoff=True,
                           remaining=task.remaining, outage=waited, task=task)
        idx = min(self.t, len(self.ep.requests) - 1)
        return Request.from_spec(self.ep.requests[idx])

    def _refresh_paths(self) -> None:
        self.adj = adjacency_lists(self.edge_index, self.edge_attr, self.n)
        self.path_latency, self.path_let, self.path_hops, self.path_success = widest_shortest_paths(
            self.request.source, self.adj, self.edge_attr, self.request.bw, self.n)
        self.degree = degrees(self.edge_index, self.n)

    # ------------------------------------------------------------------ mask
    def action_mask(self) -> np.ndarray:
        req = self.request
        max_deg = max(1.0, float(self.cfg.topology.max_neighbors))
        connectivity = np.clip(self.degree / max_deg, 0.0, 1.0)
        reachable = np.isfinite(self.path_latency)
        total_delay = self.proc_delay + np.where(reachable, self.path_latency, np.inf)
        feasible = ((~self.failed) & (self.energy > float(self.cfg.env.min_energy)) & reachable
                    & (total_delay <= req.delay_req) & (connectivity >= req.conn_req))
        if self.topology.radio_model == "log_distance":
            min_success = float(getattr(self.cfg.topology, "min_path_success", 0.0))
            feasible &= self.path_success >= min_success
        if bool(getattr(self.cfg.env, "capacity_in_mask", False)):
            feasible = feasible & (self.cpu >= req.cpu) & (self.storage >= req.storage)
        mask = np.zeros(self.num_actions, dtype=np.float32)
        mask[: self.n] = feasible.astype(np.float32)
        mask[self.reject_action] = 1.0
        return mask

    # ---------------------------------------------------------------- priors
    def heuristic_prior(self, mask: np.ndarray | None = None) -> np.ndarray:
        mask = self.action_mask() if mask is None else mask
        prior = np.zeros(self.num_actions, dtype=np.float32)
        valid = mask[: self.n] > 0.5
        if not valid.any():
            prior[self.reject_action] = 1.0
            return prior
        req = self.request
        lat = np.where(np.isfinite(self.path_latency), self.path_latency, 1.0)
        let_norm = np.clip(self.path_let / LET_HORIZON, 0.0, 1.0)
        radio_loss = (1.0 - np.clip(self.path_success, 0.0, 1.0)
                      if self.topology.radio_model == "log_distance" else np.zeros(self.n))
        deg_norm = np.clip(self.degree / max(1.0, float(self.cfg.topology.max_neighbors)), 0.0, 1.0)
        overload = np.maximum(0.0, req.cpu - self.cpu) + np.maximum(0.0, req.storage - self.storage)
        residual = np.abs(self.cpu - req.cpu) + np.abs(self.storage - req.storage)
        mode = self.prior_mode
        if mode == "noderank":
            # the published NodeRank (Cheng et al. 2011), the Hybrid's prior in its own configuration
            from baselines.published import noderank
            score = noderank(self._node_features(), self.edge_index, self.edge_attr)
        elif mode == "greedy":
            score = self.cpu + self.storage + self.reliability + 0.25 * self.energy - self.proc_delay - lat
        elif mode in {"bestfit", "shortest_path_bestfit"}:
            score = 1.0 / (1.0 + residual) + 0.35 * self.reliability - 0.45 * lat - 0.25 * self.proc_delay
        else:
            score = (0.24 * self.cpu + 0.20 * self.storage + 0.16 * self.reliability
                     + 0.10 * self.energy + 0.08 * deg_norm + 0.22 * let_norm
                     - 0.20 * self.proc_delay - 0.25 * lat - 0.25 * overload
                     - 0.15 * radio_loss)
        score = np.asarray(score, dtype=np.float64)
        vals = score[valid]; lo, hi = float(vals.min()), float(vals.max())
        prior[: self.n][valid] = 0.5 if hi - lo < 1e-9 else (score[valid] - lo) / (hi - lo)
        prior[self.reject_action] = 0.0
        return np.clip(prior, 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------- obs
    def _node_features(self) -> np.ndarray:
        mem = max(1.0, float(self.cfg.failure.recovery_memory_steps))
        max_deg = max(1.0, float(self.cfg.topology.max_neighbors))
        cols = [
            self.cpu, self.storage, self.proc_delay, self.energy, self.reliability,
            self.mobility.positions[:, 0] / self.area, self.mobility.positions[:, 1] / self.area,
            self.mobility.speed / max(float(self.cfg.network.max_speed_mps), 1e-6),
            self.mobility.is_mobile.astype(np.float64),
            self.recovery_age / mem,
            np.clip(self.degree / max_deg, 0.0, 1.0),
            np.clip(self.path_let / LET_HORIZON, 0.0, 1.0),
        ]
        if self._v4_width:
            # Verification only: an extra constant column of ones.
            cols.append(np.ones(self.n, dtype=np.float64))
        return np.stack(cols, axis=1).astype(np.float32)

    def _obs(self) -> Dict[str, np.ndarray]:
        mask = self.action_mask()
        # Hour of day as sin/cos so midnight sits next to 23:00 rather than 24
        # units away: a cue to where the day's load is heading, not just a ramp
        # that resets.
        ang = 2.0 * np.pi * self.hour() / 24.0
        svc = np.concatenate([
            self.request.vector(self.area, self.mobility.positions, self.mobility.is_mobile),
            np.array([np.sin(ang), np.cos(ang)], dtype=np.float32)])
        nodes = self._node_features()
        edges = self.edge_attr.astype(np.float32)
        if self.obs_profile == "basic":
            # MAGARL's cross-layer inputs are not part of a baseline's own observation: recovery
            # age and route lifetime (node), link lifetime (edge), and the handoff flag, remaining
            # and outage time and hour of day (request). With the verification width, the extra
            # column is zeroed as well.
            zero = BASIC_ZERO_NODE + ([NODE_FEATURE_DIM] if self._v4_width else [])
            nodes = nodes.copy(); nodes[:, zero] = 0.0
            edges = edges.copy()
            if edges.size:
                edges[:, BASIC_ZERO_EDGE] = 0.0
            svc = svc.copy(); svc[BASIC_ZERO_SERVICE] = 0.0
        return {"node_features": nodes,
                "edge_index": self.edge_index.astype(np.int64),
                "edge_attr": edges,
                "service_features": svc,
                "action_mask": mask,
                "heuristic_prior": self.heuristic_prior(mask),
                # Whether this request is a re-offered evicted task. For the rules only (NeverMigrate's
                # own rule is to refuse it); no network reads this key, so a baseline's learned
                # observation still lacks the handoff flag in the basic profile.
                "request_is_handoff": np.float32(1.0 if self.request.is_handoff else 0.0)}

    def _observe(self) -> Dict[str, np.ndarray]:
        """What the controller sees, as distinct from what is true.

        At `observation.delay_steps` = 0 this is the true state. Above zero the
        network view lags reality by that many steps, while the service vector
        stays current -- the request is arriving now, only the controller's
        picture of the network is old. The environment keeps validating actions
        against the real mask, so a placement chosen on a stale view can turn out
        to be infeasible, and is charged as an invalid action. That is the cost of
        the centralised-full-information assumption, made visible.
        """
        fresh = self._obs()
        if self._delay <= 0 and not self._backup_on:
            return fresh
        self._obs_history.append(fresh)
        if self._delay <= 0:
            return fresh
        idx = max(0, len(self._obs_history) - 1 - self._delay)
        view = dict(self._obs_history[idx])
        view["service_features"] = fresh["service_features"]
        if not self._delay_mask:
            view["action_mask"] = fresh["action_mask"]
            view["heuristic_prior"] = fresh["heuristic_prior"]
        return view

    def _orchestrator_down(self, step: int) -> bool:
        d = getattr(self.ep, "orch_down", None)
        if not self._orch_on or d is None or not len(d):
            return False
        return bool(d[min(step, len(d) - 1)])

    def _backup_action(self) -> int:
        """What the standby orchestrator does while the primary is restarting.

        Worse than the primary in the two ways a real hot-spare is worse: it runs
        a fixed rule instead of the trained policy, and its replicated view lags
        further behind. It still sees a truthful mask, because feasibility is
        enforced at the host, not by whichever controller happens to be running.
        """
        if not self._backup_on:
            return self.reject_action
        if self._backup_pol is None:
            from baselines.heuristics import HEURISTICS
            want = str(getattr(self.cfg.orchestrator, "backup_policy", "NodeRanking"))
            self._backup_pol = next((h for h in HEURISTICS if h.name == want), None)
            if self._backup_pol is None:
                raise ValueError(f"unknown orchestrator.backup_policy {want!r}")
        fresh = self._obs()
        if self._backup_delay > 0 and self._obs_history:
            idx = max(0, len(self._obs_history) - 1 - self._backup_delay)
            view = dict(self._obs_history[idx])
            view["service_features"] = fresh["service_features"]
            view["action_mask"] = fresh["action_mask"]     # host-enforced, always truthful
        else:
            view = fresh
        return int(self._backup_pol(view, rng=self.rng))

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        mask = self.action_mask()
        self.orch_down = self._orchestrator_down(self.t)
        if self.orch_down:
            # The trained policy is not in control this step. Its action is
            # discarded and the standby's is applied instead.
            self.stats_orch["down_steps"] += 1
            if self.has_request:
                action = self._backup_action()
                self.stats_orch["backup_placements"] += 1
        if self.has_request:
            reward, info = self._apply_action(int(action), mask)
        else:
            # A quiet step: no arrival, so there is nothing to decide and nothing
            # to charge for. Time, mobility and failures keep running.
            reward, info = 0.0, self._empty_info()
        self._advance_time()
        # Own configuration: evicted tasks lost at eviction cost what dropping them would.
        reward -= self._auto_drop_cost
        info["auto_dropped"] = float(self._auto_dropped_now)
        self._auto_drop_cost, self._auto_dropped_now = 0.0, 0
        # SLA is charged after the world moves, because that is what breaches it.
        reward -= float(self.cfg.reward.sla_violation) * float(getattr(self, "last_sla_rate", 0.0))
        self.t += 1
        done = self.t >= len(self.ep.requests)
        self.request = self._next_request()
        arrived = self._arrives(self.t)
        if self.fix_handoff_lifecycle:
            self.has_request = not done and (arrived or self.request.is_handoff)
        else:
            self.has_request = arrived or bool(self.handoff_queue)
        if arrived and not done:
            # The profile drew a new request for this step. If an evicted task takes
            # the slot, the new request is lost: it counts as an arrival, never served.
            self.stats["new_arrivals"] += 1
            if self.request.is_handoff:
                self.stats["displaced_arrivals"] += 1
        self._refresh_paths()
        info.update(self._step_info())
        return self._observe(), float(reward), done, info

    def _empty_info(self) -> Dict[str, float]:
        info = {k: 0.0 for k in (
            "accepted", "rejected", "invalid_action", "delay", "energy", "path_latency",
            "sla_violation", "wireless_sla_violation", "feasible_upper_bound",
            "valid_action_ratio", "is_handoff", "end_to_end_packet_loss", "path_success",
            "handoff_success", "handoff_dropped", "mobility_stability", "recovery_allocation",
            "degraded_accept", "degraded", "backup_redundancy", "backup_hosts", "topology_adapt",
            "restore_speed", "restore_steps", "migration_hops", "revenue_to_cost", "path_hops")}
        info["idle_step"] = 1.0
        info["handoff_backlog"] = float(len(self.handoff_queue))
        return info

    def _apply_action(self, action: int, mask: np.ndarray) -> Tuple[float, Dict[str, float]]:
        w = self.cfg.reward
        req = self.request
        feasible_exists = bool(mask[: self.n].sum() > 0)
        degraded = bool(self.failed.any())
        info: Dict[str, float] = {
            "accepted": 0.0, "rejected": 0.0, "invalid_action": 0.0, "delay": 0.0, "energy": 0.0,
            "path_latency": 0.0, "sla_violation": 0.0, "wireless_sla_violation": 0.0,
            "end_to_end_packet_loss": 0.0, "path_success": 0.0,
            "feasible_upper_bound": 1.0 if feasible_exists else 0.0,
            "valid_action_ratio": float(mask[: self.n].mean()),
            "is_handoff": 1.0 if req.is_handoff else 0.0, "handoff_success": 0.0,
            "handoff_dropped": 0.0, "mobility_stability": 0.0, "recovery_allocation": 0.0,
            "degraded_accept": 0.0, "degraded": 1.0 if degraded else 0.0,
            "backup_redundancy": 0.0, "backup_hosts": 0.0, "topology_adapt": 0.0,
            "restore_speed": 0.0, "restore_steps": 0.0, "migration_hops": 0.0,
            "revenue_to_cost": 0.0, "path_hops": 0.0, "idle_step": 0.0, "overload": 0.0,
            "orchestrator_down": 0.0,
            "handoff_backlog": float(len(self.handoff_queue)),
        }

        if action < 0 or action > self.reject_action or (action < self.n and mask[action] < 0.5):
            info["invalid_action"] = 1.0
            if req.is_handoff:
                self._drop(req, info)
            return -float(w.invalid_action), info

        if action == self.reject_action:
            info["rejected"] = 1.0
            if req.is_handoff:
                self._drop(req, info)
                pen = float(w.handoff_drop) * (0.35 + 0.65 * req.priority)
                return -(pen if feasible_exists else pen * 0.35), info
            return -(float(w.false_reject) if feasible_exists else float(w.correct_reject)), info

        node = int(action)
        path_lat = float(self.path_latency[node]) if np.isfinite(self.path_latency[node]) else 1.0
        path_success = float(np.clip(self.path_success[node], 0.0, 1.0))
        end_to_end_loss = 1.0 - path_success
        total_delay = float(self.proc_delay[node]) + path_lat
        energy_cost = float(self.cfg.env.energy_base) + float(self.cfg.env.energy_per_cpu) * req.cpu
        # Measured against free capacity *before* this placement consumes any.
        # Zero whenever capacity sits in the mask, because a short node was never
        # offered; with capacity out of the mask this is what lets a placement
        # score worse than a refusal.
        overload = (max(0.0, req.cpu - float(self.cpu[node]))
                    + max(0.0, req.storage - float(self.storage[node])))
        if bool(getattr(self.cfg.env, "capacity_in_mask", False)):
            self.cpu[node] = max(0.0, self.cpu[node] - req.cpu)
            self.storage[node] = max(0.0, self.storage[node] - req.storage)
        else:
            # Let it go negative: a node accumulates its own over-subscription,
            # so a second bad placement on it costs more than the first.
            self.cpu[node] -= req.cpu
            self.storage[node] -= req.storage
        self.energy[node] = max(0.0, self.energy[node] - energy_cost)

        let = float(self.path_let[node])
        horizon = max(1.0, req.remaining * float(self.cfg.mobility.time_step_s))
        stability = float(np.clip(let / horizon, 0.0, 1.0))
        recovered = float(self.recovery_age[node] > 0)
        backup = self._backup_hosts(node, mask)
        backup_bonus = float(np.clip(backup / max(1.0, float(w.backup_target)), 0.0, 1.0))
        reformed = 0.0
        if self._on_reformed(node):
            alts = [k for k in np.flatnonzero(mask[: self.n] > 0.5) if k != node]
            if any(not self._on_reformed(int(k)) for k in alts):
                reformed = 1.0
        if req.is_handoff:
            restore = float(np.exp(-req.outage / max(1e-6, float(w.restore_tau))))
            hops = req.task.hops if req.task is not None else 0
            churn_cost = float(np.clip(hops / max(1.0, float(w.continuity_cap)), 0.0, 1.0))
        else:
            restore, churn_cost = 0.0, 0.0

        # Revenue-to-cost, in the sense used by the softwarised-resource
        # literature: revenue is what the service asks for, cost is what the
        # substrate actually spends. They differ by the path -- bandwidth is
        # spent on every hop -- so a one-hop placement scores 1.0 and a long
        # path scores below it.
        eff = self.cfg.efficiency
        node_value = float(eff.alpha_cpu) * req.cpu + float(eff.beta_storage) * req.storage
        bw_value = float(eff.gamma_bandwidth) * req.bw
        n_hops = max(1.0, float(self.path_hops[node]))
        revenue = node_value + bw_value
        cost = node_value + bw_value * n_hops
        rev_to_cost = float(revenue / cost) if cost > 1e-12 else 1.0

        if req.is_handoff and req.task is not None:
            task = req.task
            task.node = node; task.hops += 1; task.is_handoff = True
            self.tasks[task.tid] = task
            self.stats["handoff_success"] += 1
            info["handoff_success"] = 1.0
        else:
            self._next_tid += 1
            self.tasks[self._next_tid] = Task(
                tid=self._next_tid, node=node, cpu=req.cpu, storage=req.storage, bw=req.bw,
                delay_req=req.delay_req, conn_req=req.conn_req, priority=req.priority,
                duration=req.duration, remaining=req.remaining, source=req.source)
        if recovered:
            self.stats["recovery_allocations"] += 1

        reward = (float(w.accept) + float(w.priority_bonus) * req.priority
                  - float(w.delay) * total_delay - float(w.energy) * energy_cost
                  + float(w.mobility_stability) * stability
                  + float(w.degraded_resilience) * (1.0 if degraded else 0.0)
                  + float(w.recovery_reuse) * recovered
                  + float(w.handoff_success) * (1.0 if req.is_handoff else 0.0)
                  + float(w.restore_speed) * restore
                  + float(w.backup_redundancy) * backup_bonus
                  + float(w.topology_adapt) * reformed
                  - float(w.continuity) * churn_cost
                  - float(w.outage_backlog) * min(len(self.handoff_queue), 5) / 5.0
                  - float(w.overload) * overload
                  - (float(getattr(w, "packet_loss", 0.0)) * end_to_end_loss
                     if self.topology.radio_model == "log_distance" else 0.0))

        if not req.is_handoff:
            self.stats["new_admitted"] += 1
        info.update({"accepted": 1.0, "delay": total_delay, "energy": energy_cost,
                     "path_latency": path_lat, "overload": overload,
                     "end_to_end_packet_loss": end_to_end_loss,
                     "path_success": path_success,
                     "mobility_stability": stability, "recovery_allocation": recovered,
                     "degraded_accept": 1.0 if degraded else 0.0, "backup_redundancy": backup_bonus,
                     "backup_hosts": float(backup), "topology_adapt": reformed,
                     "restore_speed": restore,
                     "restore_steps": float(req.outage) if req.is_handoff else 0.0,
                     "migration_hops": float(req.task.hops) if req.task is not None else 0.0,
                     "revenue_to_cost": rev_to_cost, "path_hops": n_hops})
        return float(np.clip(reward, -float(w.clip), float(w.clip))), info

    # --------------------------------------------------------------- helpers
    def _backup_hosts(self, node: int, mask: np.ndarray) -> int:
        if not (0 <= node < self.n):
            return 0
        return sum(1 for j, _ in self.adj[node] if j != node and mask[j] > 0.5)

    def _on_reformed(self, node: int) -> bool:
        return bool(self.last_rebuild_failure_triggered and node in self.gained_links)

    def _auto_drop(self, task: Task, adj=None, deg=None, defer_charge: bool = False) -> None:
        """Own configuration: an evicted task that this policy's configuration does not re-offer is
        lost at once. It counts as an evicted task dropped (handoff statistics). With
        own_config.charge_lost_evictions the step also pays the cost a policy pays for dropping a
        handoff, with the same reduction when no server could have taken it, judged on the network
        after this step's rebuild (a failure-path drop is charged after _rebuild)."""
        self.tasks.pop(task.tid, None)
        self.stats["handoff_requests"] += 1
        self.stats["handoff_dropped"] += 1
        self.stats["auto_dropped"] += 1
        self._auto_dropped_now += 1
        if not self._charge_lost:
            return
        if defer_charge:
            self._pending_drop_charge.append(task)
            return
        self._charge_drop(task, adj, deg)

    def _charge_drop(self, task: Task, adj=None, deg=None) -> None:
        pen = float(self.cfg.reward.handoff_drop) * (0.35 + 0.65 * task.priority)
        self._auto_drop_cost += pen if self._feasible_for(task, adj, deg) else pen * 0.35

    def _feasible_for(self, task: Task, adj=None, deg=None) -> bool:
        """Whether some server could take `task` now, by the conditions of action_mask, on the
        current network (fresh adjacency and degree unless given)."""
        if adj is None:
            adj = adjacency_lists(self.edge_index, self.edge_attr, self.n)
        if deg is None:
            deg = degrees(self.edge_index, self.n)
        lat, _, _, succ = widest_shortest_paths(task.source, adj, self.edge_attr, task.bw, self.n)
        max_deg = max(1.0, float(self.cfg.topology.max_neighbors))
        connectivity = np.clip(deg / max_deg, 0.0, 1.0)
        reachable = np.isfinite(lat)
        total_delay = self.proc_delay + np.where(reachable, lat, np.inf)
        ok = ((~self.failed) & (self.energy > float(self.cfg.env.min_energy)) & reachable
              & (total_delay <= task.delay_req) & (connectivity >= task.conn_req))
        if self.topology.radio_model == "log_distance":
            ok &= succ >= float(getattr(self.cfg.topology, "min_path_success", 0.0))
        if bool(getattr(self.cfg.env, "capacity_in_mask", False)):
            ok &= (self.cpu >= task.cpu) & (self.storage >= task.storage)
        return bool(ok.any())

    def _drop(self, req: Request, info: Dict[str, float]) -> None:
        if req.task is not None:
            self.tasks.pop(req.task.tid, None)
        self.stats["handoff_dropped"] += 1
        info["handoff_dropped"] = 1.0

    def _release(self, task: Task) -> None:
        if 0 <= task.node < self.n:
            self.cpu[task.node] = min(self.free_cpu_ceiling[task.node], self.cpu[task.node] + task.cpu)
            self.storage[task.node] = min(self.free_storage_ceiling[task.node],
                                          self.storage[task.node] + task.storage)

    # -------------------------------------------------------- time advancing
    def _advance_time(self) -> None:
        done = []
        for tid, task in self.tasks.items():
            task.remaining -= 1
            if task.remaining <= 0:
                done.append(tid)
        queued = {t.tid for t in self.handoff_queue}
        for tid in done:
            task = self.tasks.pop(tid)
            if task.node >= 0:
                self._release(task)
                self.stats["tasks_completed"] += 1
                # `tasks_completed` also counts a task whose host failed and that was
                # still waiting in the handoff queue when its time ran out (its `node`
                # field still names the failed host). A task is SERVED only if it ran
                # its whole duration on a live server.
                if tid in queued or bool(self.failed[task.node]):
                    self.stats["queue_expired"] += 1
                else:
                    self.stats["tasks_served"] += 1
            else:
                self.stats["queue_expired"] += 1
                # Ran out of lifetime while waiting to be re-placed. Its resources
                # were already returned at eviction, so releasing again would credit
                # the network capacity it never had.
                self.stats["expired_in_queue"] += 1

        self.last_displacement = self.mobility.step(~self.failed)
        n_fail, n_rec = self._apply_schedule()
        forced = n_fail > 0 or n_rec > 0
        if forced or (self.t % max(1, int(self.cfg.topology.rebuild_interval)) == 0):
            self._rebuild(forced)
        if self._pending_drop_charge:
            adj = adjacency_lists(self.edge_index, self.edge_attr, self.n)
            deg = degrees(self.edge_index, self.n)
            for task in self._pending_drop_charge:
                self._charge_drop(task, adj, deg)
            self._pending_drop_charge = []
        self._queue_broken()

    def _apply_schedule(self) -> Tuple[int, int]:
        """Apply this step's pre-rolled failures and recoveries from the episode."""
        ep, t = self.ep, self.t
        self.recovery_age = np.maximum(0, self.recovery_age - 1)
        n_rec = 0
        if t in ep.recoveries:
            ids = np.array(ep.recoveries[t], dtype=int)
            fr = np.array(ep.restore_fracs.get(t, [0.7] * len(ids)))
            self.failed[ids] = False
            self.cap_cpu[ids] *= fr; self.cap_storage[ids] *= fr
            load = float(np.clip(getattr(self.cfg.env, "initial_load", 0.0), 0.0, 0.999))
            self.free_cpu_ceiling[ids] = self.cap_cpu[ids] * (1.0 - load)
            self.free_storage_ceiling[ids] = self.cap_storage[ids] * (1.0 - load)
            self.cpu[ids] = self.free_cpu_ceiling[ids]
            self.storage[ids] = self.free_storage_ceiling[ids]
            self.energy[ids] = np.maximum(self.energy[ids], 0.5 * fr)
            self.reliability[ids] = np.maximum(self.reliability[ids], 0.6 * fr)
            self.recovery_age[ids] = int(self.cfg.failure.recovery_memory_steps)
            n_rec = len(ids); self.stats["recoveries"] += n_rec

        n_fail = 0
        if t in ep.failures:
            seeds = np.array(ep.failures[t], dtype=int)
            ids = set(int(x) for x in seeds)
            # Only the seeds the record marks regional take their neighbourhood
            # with them -- `failure.regional_prob` decided that at build time.
            # The expansion itself needs live positions, so it happens here; the
            # seed set and the regional flag are fixed, which is what keeps
            # episodes comparable across models.
            radius = float(self.cfg.failure.regional_radius_m)
            regional = np.array(ep.regional.get(t, []), dtype=int)
            if radius > 0 and regional.size:
                for s in regional:
                    d = np.linalg.norm(self.mobility.positions - self.mobility.positions[s], axis=1)
                    ids.update(int(x) for x in np.flatnonzero((d <= radius) & (~self.failed)))
            cap = int(round(float(self.cfg.failure.max_failed_fraction) * self.n))
            allow = max(0, cap - int(self.failed.sum()))
            hit = np.array(sorted(ids)[:allow], dtype=int)
            if hit.size:
                self.failed[hit] = True
                self.recovery_age[hit] = 0
                self.cpu[hit] = 0.0; self.storage[hit] = 0.0
                self.energy[hit] = 0.0; self.reliability[hit] = 0.0
                n_fail = int(hit.size); self.stats["failures"] += n_fail
                lost = set(int(x) for x in hit)
                for task in list(self.tasks.values()):
                    if task.node in lost and task.remaining > 0 and task not in self.handoff_queue:
                        if self.relief != "all":
                            # no failover in this configuration; charged after the rebuild
                            self._auto_drop(task, defer_charge=True)
                            continue
                        if self.fix_handoff_lifecycle:
                            # The failure already cleared this server's free
                            # capacity. Queue expiry must not release the task
                            # again or count it as a hosted completion.
                            task.node = -1
                        task.evicted_at = self.t
                        self.handoff_queue.append(task)
        return n_fail, n_rec

    def _rebuild(self, failure_triggered: bool) -> None:
        old = self.edge_index
        self.edge_index, self.edge_attr = self.topology.build(
            self.mobility.positions, self.mobility.velocity, self.mobility.is_mobile, self.failed)
        self.last_churn = MobilityAwareTopology.churn(old, self.edge_index)
        self.last_rebuild_failure_triggered = bool(failure_triggered)

        def pairs(e):
            if e.size == 0:
                return set()
            return set(zip(np.minimum(e[0], e[1]).tolist(), np.maximum(e[0], e[1]).tolist()))
        self.gained_links = {x for pair in (pairs(self.edge_index) - pairs(old)) for x in pair}

    def _queue_broken(self) -> None:
        self.last_sla_rate = 0.0
        self.last_wireless_sla_rate = 0.0
        if not self.tasks:
            return
        adj = adjacency_lists(self.edge_index, self.edge_attr, self.n)
        queued = {t.tid for t in self.handoff_queue}
        cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
        breaches = wireless_breaches = checked = 0
        min_success = float(getattr(self.cfg.topology, "min_path_success", 0.0))
        for task in list(self.tasks.values()):
            if task.tid in queued or task.remaining <= 0 or task.node < 0:
                continue          # queued or awaiting re-placement: not hosted
            checked += 1
            key = (task.source, round(task.bw, 3))
            if key not in cache:
                lat_all, _, _, success_all = widest_shortest_paths(
                    task.source, adj, self.edge_attr, task.bw, self.n)
                cache[key] = (lat_all, success_all)
            lat = cache[key][0][task.node]
            path_success = cache[key][1][task.node]
            if self.failed[task.node] or not np.isfinite(lat):
                self._release(task)
                if self.relief == "none" or (self.relief == "mobility" and self.failed[task.node]):
                    self._auto_drop(task, adj, degrees(self.edge_index, self.n))
                    continue
                # node = -1 marks "alive but not hosted anywhere". The task stays
                # in self.tasks because _next_request uses membership there as the
                # liveness test, but it must no longer be released again, counted
                # as completed, or count against its old host.
                task.node = -1
                task.evicted_at = self.t
                self.handoff_queue.append(task)
            else:
                # Still reachable, but no longer inside the budget it was admitted
                # under. The mask guarantees the delay bound at placement time and
                # nothing re-checked it afterwards, so this is the only place a
                # latency SLA can actually be breached -- by the network moving.
                delay_breach = float(self.proc_delay[task.node]) + float(lat) > task.delay_req
                wireless_breach = (self.topology.radio_model == "log_distance"
                                   and float(path_success) < min_success)
                breaches += int(delay_breach or wireless_breach)
                wireless_breaches += int(wireless_breach)
        self.last_sla_rate = breaches / max(1, checked)
        self.last_wireless_sla_rate = wireless_breaches / max(1, checked)

    # ----------------------------------------------------------------- stats
    def _bandwidth_demand(self) -> float:
        """Bandwidth asked for by live tasks, over the network's total link capacity.

        Bandwidth is a *constraint* here, not a reserved resource: a path has to
        be able to carry the request, but nothing is decremented when it does.
        So this is demand, not occupancy, and is named to say so.
        """
        if self.edge_index.size == 0:
            return 0.0
        total = float(self.edge_attr[:, 0].sum()) / 2.0    # edges are stored both ways
        if total <= 1e-9:
            return 0.0
        want = float(sum(t.bw for t in self.tasks.values()))
        return float(min(want / total, 1.0))

    def _step_info(self) -> Dict[str, float]:
        # Utilisation is measured over LIVE nodes only. A failed node has its
        # resources zeroed while its capacity stays on the books, so including it
        # scored it as fully used -- which made this metric a restatement of the
        # failure schedule (identical for every model by construction) rather than
        # a measure of allocation. `failed_fraction` reports that separately.
        live = ~self.failed
        n_live = max(1, int(live.sum()))
        # Measured against the ceiling this episode may actually use, so a static
        # background load does not sit in the number as a constant offset and
        # flatten it into something that cannot separate two policies.
        cpu_used = np.clip((self.free_cpu_ceiling[live] - self.cpu[live])
                           / np.maximum(self.free_cpu_ceiling[live], 1e-8), 0.0, 1.0)
        sto_used = np.clip((self.free_storage_ceiling[live] - self.storage[live])
                           / np.maximum(self.free_storage_ceiling[live], 1e-8), 0.0, 1.0)
        denom = n_live * float(np.sum(cpu_used ** 2))
        jain = float((np.sum(cpu_used) ** 2) / denom) if denom > 1e-12 else 1.0
        path_loss = np.asarray(self.topology.last_path_loss_db, dtype=float)
        snr = np.asarray(self.topology.last_snr_db, dtype=float)
        path_loss = path_loss[np.isfinite(path_loss)]
        snr = snr[np.isfinite(snr)]
        return {"orchestrator_down": 1.0 if self.orch_down else 0.0,
                "sla_violation": float(getattr(self, "last_sla_rate", 0.0)),
                "wireless_sla_violation": float(getattr(self, "last_wireless_sla_rate", 0.0)),
                "mean_link_path_loss_db": float(path_loss.mean()) if path_loss.size else 0.0,
                "mean_link_snr_db": float(snr.mean()) if snr.size else 0.0,
                "radio_outage_rate": float(self.topology.last_radio_outage_rate),
                "hour_of_day": self.hour(),
                "night": 1.0 if self.is_night() else 0.0,
                "cpu_utilization": float(cpu_used.mean()),
                "storage_utilization": float(sto_used.mean()),
                "link_bandwidth_demand": self._bandwidth_demand(),
                "load_balance_jain": jain,
                "link_churn": float(self.last_churn),
                "mobility_displacement": float(self.last_displacement),
                "failed_fraction": float(self.failed.mean()),
                "active_tasks": float(len(self.tasks)),
                "pending_handoffs": float(len(self.handoff_queue))}

    def episode_summary(self) -> Dict[str, float]:
        s = self.stats
        req = max(1, s["handoff_requests"])
        ongoing = len(self.tasks)       # admitted, neither finished nor lost when the episode ends
        arrivals, admitted, served = s["new_arrivals"], s["new_admitted"], s["tasks_served"]
        return {"new_arrival_count": float(arrivals),
                "displaced_arrival_count": float(s["displaced_arrivals"]),
                "new_admitted_count": float(admitted),
                "served_count": float(served),
                "dropped_after_admission_count": float(s["handoff_dropped"]),
                "expired_after_admission_count": float(s["queue_expired"]),
                "ongoing_at_end_count": float(ongoing),
                # Served ratio: requests that were admitted and ran to the end of their
                # duration on a live server, over the requests that arrived, leaving out
                # the admitted tasks still unfinished when the episode ends.
                "served_ratio": float(served) / max(1.0, float(arrivals - ongoing)),
                "served_after_admission": float(served) / max(1.0, float(admitted - ongoing)),
                "handoff_request_count": float(s["handoff_requests"]),
                "handoff_success_rate": float(s["handoff_success"]) / req,
                "handoff_drop_rate": float(s["handoff_dropped"]) / req,
                "tasks_completed": float(s["tasks_completed"]),
                "recovery_allocations": float(s["recovery_allocations"]),
                "expired_in_queue": float(s["expired_in_queue"]),
                "orchestrator_down_steps": float(self.stats_orch["down_steps"]),
                "orchestrator_backup_placements": float(self.stats_orch["backup_placements"]),
                "node_failures": float(s["failures"]),
                "node_recoveries": float(s["recoveries"]),
                "auto_dropped_count": float(s["auto_dropped"]),
                "episode_family": self.ep.family,
                "episode_nodes": float(self.ep.num_nodes)}
