"""Episode dataset: generation, splits, persistence.

Every episode is generated
**once**, written to disk, and replayed identically by every model. That buys
three things:

1. **Disjoint train / val / test splits.** Models train on `train`, are selected
   on `val`, and are reported on `test`, which they never touch during learning.
2. **Exact fairness.** The topology, the request sequence *and* the failure
   schedule are fixed in the record. Every model therefore faces the same
   network, the same demands and the same failures at the same steps. Sampling
   failures online would mean two policies diverge
   into different random streams as soon as their actions differ, so they are no
   longer solving the same problem.
3. **Reproducibility that survives a code change.** A manifest records the
   generator parameters and a content hash, so a result can be traced to the
   exact data that produced it.

An `EpisodeSpec` is pure data: no torch, no simulator state.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

SPLITS = ("train", "val", "test")


@dataclass
class RequestSpec:
    """One service request, fully determined in advance."""
    cpu: float
    storage: float
    bw: float
    delay_req: float
    conn_req: float
    priority: float
    duration: int
    source: int
    traffic_class: str


@dataclass
class EpisodeSpec:
    """One complete, replayable episode."""
    episode_id: int
    split: str
    family: str                 # topology family used to place/connect nodes
    placement: str              # node placement pattern
    num_nodes: int
    seed: int

    positions: np.ndarray       # [N, 2]
    is_mobile: np.ndarray       # [N] bool
    patterns: List[str]         # [N] mobility pattern per node
    speeds: np.ndarray          # [N]
    headings: np.ndarray        # [N]

    cap_cpu: np.ndarray         # [N]
    cap_storage: np.ndarray     # [N]
    proc_delay: np.ndarray      # [N]
    energy: np.ndarray          # [N]
    reliability: np.ndarray     # [N]

    requests: List[RequestSpec]
    # Hour of day at step 0, and which steps actually carry an arrival. Both are
    # fixed in the record, so every model sees the same demand curve.
    start_hour: float = 6.0
    arrivals: np.ndarray = field(default_factory=lambda: np.ones(0, dtype=bool))
    # Steps on which the primary orchestrator is down. Fixed here for the same
    # reason node failures are: two policies must face identical control-plane
    # outages or part of any score gap is just one of them having been luckier.
    orch_down: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    # step -> node ids that fail at that step; and step -> ids that recover.
    failures: Dict[int, List[int]] = field(default_factory=dict)
    recoveries: Dict[int, List[int]] = field(default_factory=dict)
    restore_fracs: Dict[int, List[float]] = field(default_factory=dict)
    # step -> the subset of that step's failures that are *regional*: they take
    # their live neighbourhood down with them. Which seeds are regional is fixed
    # here; the neighbourhood depends on live positions, so the environment does
    # the expansion.
    regional: Dict[int, List[int]] = field(default_factory=dict)

    def hour_at(self, step: int, total_steps: int) -> float:
        """Hour of day at a given step; one episode spans exactly 24 hours."""
        return (self.start_hour + 24.0 * (step / max(1, total_steps))) % 24.0

    def summary(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "arrivals": int(self.arrivals.sum()) if self.arrivals.size else len(self.requests),
            "split": self.split,
            "family": self.family,
            "placement": self.placement,
            "num_nodes": self.num_nodes,
            "requests": len(self.requests),
            "failure_events": sum(len(v) for v in self.failures.values()),
            "recovery_events": sum(len(v) for v in self.recoveries.values()),
            "mobile_nodes": int(self.is_mobile.sum()),
        }


# --------------------------------------------------------------------- builder
class EpisodeBuilder:
    """Generates episodes from a config. One instance per split for clean seeding."""

    def __init__(self, cfg, split: str, seed: int):
        self.cfg = cfg
        self.split = split
        self.rng = np.random.default_rng(seed)
        self.area = float(cfg.network.area_size_m)

    # ------------------------------------------------------------- placement
    def _place(self, n: int, placement: str) -> np.ndarray:
        """Node positions. Placement is what survives mobility, so it -- not a
        static edge generator -- is how topology *structure* is varied here."""
        rng, area = self.rng, self.area
        if placement == "uniform":
            return rng.uniform(0, area, size=(n, 2))
        if placement == "clustered":
            # Hub-and-spoke: a few dense centres with a sparse periphery. Gives a
            # heavy-tailed degree distribution -- the property that made
            # Barabasi-Albert interesting -- while keeping links geometric.
            k = max(2, int(self.cfg.topology.cluster_count))
            centres = rng.uniform(area * 0.15, area * 0.85, size=(k, 2))
            spread = float(self.cfg.topology.cluster_spread_m)
            which = rng.integers(0, k, size=n)
            pos = centres[which] + rng.normal(0, spread, size=(n, 2))
            # a sparse periphery so the graph is not purely k disconnected blobs
            stray = rng.random(n) < float(self.cfg.topology.cluster_stray_frac)
            pos[stray] = rng.uniform(0, area, size=(int(stray.sum()), 2))
            return np.clip(pos, 0, area)
        if placement == "grid":
            side = int(np.ceil(np.sqrt(n)))
            xs, ys = np.meshgrid(np.linspace(0, area, side), np.linspace(0, area, side))
            pts = np.stack([xs.ravel(), ys.ravel()], axis=1)[:n]
            jitter = float(self.cfg.topology.grid_jitter_m)
            return np.clip(pts + rng.normal(0, jitter, pts.shape), 0, area)
        if placement == "corridor":
            # Density concentrated along a diagonal route: roads, transit lines.
            t = rng.random(n)
            base = np.stack([t * area, t * area], axis=1)
            off = rng.normal(0, float(self.cfg.topology.corridor_width_m), size=(n, 2))
            return np.clip(base + off, 0, area)
        raise ValueError(f"unknown placement {placement!r}")

    # -------------------------------------------------------------- mobility
    def _mobility(self, n: int) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
        cfg, rng = self.cfg, self.rng
        count = int(round(float(cfg.network.mobile_fraction) * n))
        ids = rng.choice(n, size=count, replace=False) if count else np.array([], dtype=int)
        is_mobile = np.zeros(n, dtype=bool)
        is_mobile[ids] = True

        mix = {k: float(v) for k, v in cfg.mobility.patterns.items() if float(v) > 0 and k != "static"}
        names = list(mix)
        weights = np.array([mix[k] for k in names], dtype=float)
        total = weights.sum()
        if not names or total <= 0.0:
            raise ValueError(
                "mobility.patterns must contain at least one non-static entry with a "
                "positive weight; got " + repr(dict(cfg.mobility.patterns)))
        weights = weights / total
        patterns = ["static"] * n
        for i in ids:
            patterns[int(i)] = str(rng.choice(names, p=weights))

        lo, hi = float(cfg.network.min_speed_mps), float(cfg.network.max_speed_mps)
        speeds = np.zeros(n)
        speeds[ids] = rng.uniform(lo, hi, size=count)
        headings = rng.uniform(0, 2 * np.pi, size=n)
        return is_mobile, patterns, speeds, headings

    # -------------------------------------------------------------- requests
    def _requests(self, n: int, steps: int, is_mobile: np.ndarray) -> List[RequestSpec]:
        cfg, rng = self.cfg, self.rng
        mix = cfg.service.traffic_mix
        classes = list(mix)
        probs = np.array([float(mix[c]) for c in classes]); probs /= probs.sum()
        mobile_ids = np.flatnonzero(is_mobile)
        static_ids = np.flatnonzero(~is_mobile)
        out: List[RequestSpec] = []
        for _ in range(steps):
            cls = str(rng.choice(classes, p=probs))
            spec = getattr(cfg.service, cls)
            want_mobile = rng.random() < float(cfg.service.mobile_source_prob)
            pool = mobile_ids if (want_mobile and mobile_ids.size) else (static_ids if static_ids.size else np.arange(n))
            d_lo, d_hi = spec["duration"]
            c_lo, c_hi = cfg.service.connectivity_req
            p_lo, p_hi = cfg.service.priority
            out.append(RequestSpec(
                cpu=float(rng.uniform(*spec["cpu"])),
                storage=float(rng.uniform(*spec["storage"])),
                bw=float(rng.uniform(*spec["bw"])),
                delay_req=float(rng.uniform(*spec["delay"])),
                conn_req=float(rng.uniform(c_lo, c_hi)),
                priority=float(rng.uniform(p_lo, p_hi)),
                duration=int(rng.integers(int(d_lo), int(d_hi) + 1)),
                source=int(rng.choice(pool)),
                traffic_class=cls,
            ))
        return out

    def _arrivals(self, steps: int) -> Tuple[np.ndarray, float]:
        """Which steps carry a request, drawn from the hour-of-day profile.

        Demand is modelled by *whether* a request arrives, not by making requests
        bigger, so a quiet hour leaves genuinely spare capacity rather than
        smaller tasks occupying the same hosts.
        """
        d = getattr(self.cfg, "diurnal", None)
        if d is None or not bool(d.enabled):
            return np.ones(steps, dtype=bool), 0.0
        start = float(d.start_hour)
        profile = [float(x) for x in d.profile]
        hours = (start + 24.0 * (np.arange(steps) / max(1, steps))) % 24.0
        intensity = np.array([profile[int(h) % len(profile)] for h in hours])
        return self.rng.random(steps) < intensity, start

    def _orchestrator_outages(self, steps: int) -> np.ndarray:
        """Pre-roll primary-orchestrator downtime: failure, then a restart window."""
        o = getattr(self.cfg, "orchestrator", None)
        down = np.zeros(steps, dtype=bool)
        if o is None or not bool(o.enabled):
            return down
        p = float(o.failure_prob)
        hold = max(1, int(o.recovery_steps))
        t = 0
        while t < steps:
            if self.rng.random() < p:
                down[t:t + hold] = True
                t += hold
            else:
                t += 1
        return down

    # ------------------------------------------------------- failure schedule
    def _failure_schedule(self, n: int, steps: int) -> Tuple[Dict, Dict, Dict, Dict]:
        """Pre-roll every failure and recovery.

        Fixing these in the record is what makes the comparison exact: two
        policies see identical outages at identical steps, so a difference in
        their scores cannot come from one of them having had an easier episode.

        Returns (failures, recoveries, restore_fracs, regional).
        """
        cfg, rng = self.cfg, self.rng
        f, r, fr, g = {}, {}, {}, {}
        failed = np.zeros(n, dtype=bool)
        cap = int(round(float(cfg.failure.max_failed_fraction) * n))
        lo, hi = cfg.failure.recovery_restore

        for t in range(steps):
            # recoveries first, mirroring the environment's own ordering
            down = np.flatnonzero(failed)
            if down.size:
                hit = down[rng.random(down.size) < float(cfg.failure.node_recovery_prob)]
                if hit.size:
                    failed[hit] = False
                    r[t] = [int(x) for x in hit]
                    fr[t] = [float(x) for x in rng.uniform(float(lo), float(hi), size=hit.size)]

            alive = np.flatnonzero(~failed)
            budget = max(0, cap - int(failed.sum()))
            if alive.size and budget:
                hit = alive[rng.random(alive.size) < float(cfg.failure.node_failure_prob)]
                if hit.size > budget:
                    hit = rng.choice(hit, size=budget, replace=False)
                if hit.size:
                    failed[hit] = True
                    f[t] = [int(x) for x in hit]
                    # Roll which of this step's seeds are regional. Doing it here
                    # rather than in the environment is what keeps it comparable:
                    # every model replays the same regional/isolated split.
                    reg = hit[rng.random(hit.size) < float(cfg.failure.regional_prob)]
                    if reg.size:
                        g[t] = [int(x) for x in reg]
        return f, r, fr, g

    # ----------------------------------------------------------------- build
    def build(self, episode_id: int, family: str, placement: str, num_nodes: int) -> EpisodeSpec:
        cfg, rng = self.cfg, self.rng
        n = int(num_nodes)
        steps = int(cfg.env.max_steps)
        pos = self._place(n, placement)
        is_mobile, patterns, speeds, headings = self._mobility(n)
        cl, ch = cfg.env.capacity_range
        dl, dh = cfg.env.proc_delay_range
        rl, rh = cfg.env.reliability_range
        arrivals, start_hour = self._arrivals(steps)
        orch_down = self._orchestrator_outages(steps)
        f, r, fr, g = self._failure_schedule(n, steps)
        return EpisodeSpec(
            episode_id=episode_id, split=self.split, family=family, placement=placement,
            num_nodes=n, seed=int(rng.integers(1 << 30)),
            positions=pos, is_mobile=is_mobile, patterns=patterns,
            speeds=speeds, headings=headings,
            cap_cpu=rng.uniform(cl, ch, n), cap_storage=rng.uniform(cl, ch, n),
            proc_delay=rng.uniform(dl, dh, n), energy=rng.uniform(0.6, 1.0, n),
            reliability=rng.uniform(rl, rh, n),
            requests=self._requests(n, steps, is_mobile),
            start_hour=start_hour, arrivals=arrivals, orch_down=orch_down,
            failures=f, recoveries=r, restore_fracs=fr, regional=g,
        )


# ------------------------------------------------------------------ dataset io
def build_dataset(cfg, out_dir: str | Path, seed: int = 42, log=print) -> Dict[str, Any]:
    """Generate train/val/test splits and write them with a manifest."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = cfg.data
    families = list(d.families)
    placements = list(d.placements)
    sizes = [int(x) for x in d.node_sizes]
    counts = {"train": int(d.train_episodes), "val": int(d.val_episodes), "test": int(d.test_episodes)}

    manifest: Dict[str, Any] = {"splits": {}, "families": families, "placements": placements,
                                "node_sizes": sizes, "seed": seed,
                                "max_steps": int(cfg.env.max_steps)}
    for i, split in enumerate(SPLITS):
        builder = EpisodeBuilder(cfg, split, seed=seed + 1000 * (i + 1))
        eps: List[EpisodeSpec] = []
        for k in range(counts[split]):
            fam = families[k % len(families)]
            place = placements[k % len(placements)]
            n = sizes[k % len(sizes)]
            eps.append(builder.build(k, fam, place, n))
        path = out / f"{split}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(eps, fh, protocol=4)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        manifest["splits"][split] = {
            "episodes": len(eps), "file": path.name, "sha256_16": digest,
            "families": sorted({e.family for e in eps}),
            "sizes": sorted({e.num_nodes for e in eps}),
        }
        log(f"  {split:<6} {len(eps):>4} episodes  sha={digest}  "
            f"families={sorted({e.family for e in eps})}  sizes={sorted({e.num_nodes for e in eps})}")

    # Held-out scalability probes: extra test sets at node counts the models
    # never trained on. A policy that scores per node from local attributes has
    # nothing to transfer; one that reasons over neighbourhood structure should.
    sizes = [int(x) for x in (getattr(d, "transfer_node_sizes", None) or [])]
    manifest["transfer_node_sizes"] = sizes
    for size in sizes:
        builder = EpisodeBuilder(cfg, f"transfer_{size}", seed=seed + 7000 + size)
        eps = [builder.build(k, families[k % len(families)], placements[k % len(placements)], size)
               for k in range(counts["test"])]
        path = out / f"transfer_{size}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(eps, fh, protocol=4)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        manifest["splits"][f"transfer_{size}"] = {
            "episodes": len(eps), "file": path.name, "sha256_16": digest,
            "families": sorted({e.family for e in eps}), "sizes": [size],
        }
        log(f"  {'tx' + str(size):<6} {len(eps):>4} episodes  sha={digest}  {size} nodes (held out)")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_split(dataset_dir: str | Path, split: str) -> List[EpisodeSpec]:
    path = Path(dataset_dir) / f"{split}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — build the dataset first:\n"
            f"    python scripts/build_dataset.py"
        )
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_manifest(dataset_dir: str | Path) -> Dict[str, Any]:
    p = Path(dataset_dir) / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}
