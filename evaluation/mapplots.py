"""Map recorder and map plots .

Two parts, so that the maps appear with the results and cost nothing in the numbers:

* MapRecorder -- an observer that evaluate() calls (optional argument). It is observe-only: it reads the
  environment after each step, copies arrays, draws no random number and changes nothing, so every
  metric is identical with and without it. It records only representative test episodes, one per layout
  (uniform, clustered, grid, corridor), the same episode ids for every policy and seed, and only the main
  (test_*) view. One compact npz per policy, seed and episode goes to <results>/map_data/.
* plot_maps() -- four map types (topology, allocation, path loss and SNR, mobility trace), each written
  as PDF and PNG into <results>/maps/ from the saved npz files. matplotlib is optional: without it, or if
  plotting raises, one line is printed and the run still finishes with all CSV files intact.

The result figures (journal style) live in evaluation/resultfigs.py; plot_all() calls both.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

LAYOUTS = ("uniform", "clustered", "grid", "corridor")
SCHEMA_VERSION = 2          # version of the saved map data layout
JUMP_FRACTION = 0.1         # a step longer than this share of the area is a jump (not drawn in the mobility trace)
OUTAGE_LOSS = 0.2          # a link with packet loss at or above this is "outage-prone" in the maps


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")


# ------------------------------------------------------------------ choosing episodes
def representative_episodes(episodes: Sequence, n_test: int,
                            layouts: Sequence[str] = LAYOUTS) -> Dict[int, str]:
    """{episode index: layout}: for each layout the lowest index below n_test with that layout.
    Depends on the stored episodes only, never on the policy or the seed."""
    out: Dict[int, str] = {}
    for layout in layouts:
        for k in range(min(int(n_test), len(episodes))):
            if str(getattr(episodes[k], "placement", "")) == layout:
                out[k] = layout
                break
    return out


# ------------------------------------------------------------------ recorder
class MapRecorder:
    """Observe-only recorder for evaluate(). Every hook is guarded: a failure disables the recorder
    and is reported once, and never reaches the run."""

    def __init__(self, maps_dir, policy: str, seed: int, wanted: Dict[int, str],
                 proposed: bool = False, snapshots: int = 5):
        self.dir = Path(maps_dir)
        self.policy, self.seed, self.proposed = str(policy), int(seed), bool(proposed)
        self.wanted = dict(wanted)
        self.snapshots = max(2, int(snapshots))
        self.active = False
        self.broken: Optional[str] = None
        self.written: List[str] = []
        self._pre = None

    # -- hooks called by evaluate() --------------------------------------------------------------
    def begin(self, env, ep_index: int) -> None:
        self.active = False
        if self.broken or int(ep_index) not in self.wanted:
            return
        try:
            self.ep_index = int(ep_index)
            self.layout = self.wanted[self.ep_index]
            self.T = len(env.ep.requests)
            self.n = int(env.n)
            self.frames = {k: [] for k in ("pos", "failed", "load")}
            self.steps = {k: [] for k in ("act", "accepted", "has_request", "src", "src_xy", "handoff",
                                          "ho_ok", "ho_drop", "churn", "rebuilt", "t")}
            self._snap_pick = self._snapshot_steps()
            self.snap = {"frame": [], "src": [], "dst": [], "attr": [], "pl": [], "snr": [], "ptr": [0]}
            self._edge_ref = None
            self._frame(env)
            self._snapshot(env, 0)
            self.active = True
        except Exception as exc:                          # noqa: BLE001 - never reach the run
            self._fail(exc)

    def pre(self, env) -> None:
        if not self.active:
            return
        try:
            has = bool(getattr(env, "has_request", True))
            req = getattr(env, "request", None)
            src = int(req.source) if (has and req is not None) else -1
            xy = (np.array(env.mobility.positions[src], dtype=np.float32) if src >= 0
                  else np.full(2, np.nan, dtype=np.float32))
            self._pre = (has, src, xy, int(env.t))
        except Exception as exc:                          # noqa: BLE001
            self._fail(exc)

    def post(self, env, act, info) -> None:
        if not self.active:
            return
        try:
            has, src, xy, t = self._pre
            s = self.steps
            accepted = bool(info.get("accepted", 0)) and int(act) != int(env.reject_action)
            s["act"].append(int(act) if accepted else -1)
            s["accepted"].append(accepted)
            s["has_request"].append(has)
            s["src"].append(src)
            s["src_xy"].append(xy)
            s["handoff"].append(bool(info.get("is_handoff", 0)))
            s["ho_ok"].append(bool(info.get("handoff_success", 0)))
            s["ho_drop"].append(bool(info.get("handoff_dropped", 0)))
            s["churn"].append(float(info.get("link_churn", 0.0)))
            s["t"].append(t)
            rebuilt = env.edge_index is not self._edge_ref
            s["rebuilt"].append(bool(rebuilt))
            self._frame(env)
            j = len(s["t"])                               # frames recorded after j steps = j + 1
            if rebuilt and j in self._snap_pick:
                self._snapshot(env, j)
        except Exception as exc:                          # noqa: BLE001
            self._fail(exc)

    def end(self, env) -> None:
        if not self.active:
            return
        self.active = False
        try:
            self._write(env)
        except Exception as exc:                          # noqa: BLE001
            self._fail(exc)

    def close(self) -> None:
        pass

    # -- internals -------------------------------------------------------------------------------
    def _fail(self, exc) -> None:
        self.active = False
        if self.broken is None:
            self.broken = f"{type(exc).__name__}: {exc}"
            print(f"  map recording stopped for {self.policy} seed {self.seed}: {self.broken}")

    def _snapshot_steps(self) -> set:
        """Frame indices (steps completed) at which to keep the links. A rebuild happens when the
        executed step has an even index, so the links match the positions after an odd count."""
        picks = set()
        for f in np.linspace(0.0, 1.0, self.snapshots):
            j = int(round(f * self.T))
            if j % 2 == 0:
                j += 1
            picks.add(min(j, self.T if self.T % 2 == 1 else self.T - 1))
        picks.discard(0)
        return picks

    def _frame(self, env) -> None:
        self._edge_ref = env.edge_index
        f = self.frames
        f["pos"].append(np.array(env.mobility.positions, dtype=np.float32))
        f["failed"].append(np.array(env.failed, dtype=bool))
        ceil = np.maximum(np.asarray(env.free_cpu_ceiling, dtype=np.float64), 1e-9)
        f["load"].append(np.clip((ceil - np.asarray(env.cpu, dtype=np.float64)) / ceil, 0.0, 1.0)
                         .astype(np.float32))

    def _snapshot(self, env, j: int) -> None:
        ei = np.asarray(env.edge_index)
        keep = ei[0] < ei[1]                              # each link is stored both ways
        n = int(keep.sum())
        sn = self.snap
        sn["frame"].append(j)
        sn["src"].append(ei[0][keep].astype(np.int16))
        sn["dst"].append(ei[1][keep].astype(np.int16))
        sn["attr"].append(np.array(env.edge_attr, dtype=np.float32)[keep])
        pl = np.array(env.topology.last_path_loss_db, dtype=np.float32)
        snr = np.array(env.topology.last_snr_db, dtype=np.float32)
        sn["pl"].append(pl[keep] if pl.shape[0] == keep.shape[0] else np.full(n, np.nan, np.float32))
        sn["snr"].append(snr[keep] if snr.shape[0] == keep.shape[0] else np.full(n, np.nan, np.float32))
        sn["ptr"].append(sn["ptr"][-1] + n)

    def _write(self, env) -> None:
        topo, s, f, sn = env.topology, self.steps, self.frames, self.snap

        def cat(key, shape, dtype):
            return np.concatenate(sn[key]) if sn[key] else np.zeros(shape, dtype)

        meta = dict(
            schema=SCHEMA_VERSION, policy=self.policy, proposed=self.proposed, seed=self.seed,
            episode=self.ep_index, layout=self.layout, area=float(env.area),
            n=self.n, steps=len(s["t"]), dt=float(getattr(env.cfg.mobility, "time_step_s", 1.0)),
            radio_model=str(topo.radio_model), pl_ref_db=float(topo.reference_path_loss_db),
            pl_exponent=float(topo.path_loss_exponent), d0=float(topo.d0_m),
            shadow_std_db=float(topo.shadowing_std_db), noise_dbm=float(topo.noise_power_dbm),
            tx_dbm=float(topo.tx_power_dbm), gain_db=float(topo.antenna_gain_db),
        )
        arrays = dict(
            is_mobile=np.array(env.mobility.is_mobile, dtype=bool),
            pos=np.stack(f["pos"]), failed=np.stack(f["failed"]),
            load=np.stack(f["load"]),
            act=np.array(s["act"], dtype=np.int16), accepted=np.array(s["accepted"], dtype=bool),
            has_request=np.array(s["has_request"], dtype=bool), src=np.array(s["src"], dtype=np.int16),
            src_xy=np.stack(s["src_xy"]) if s["src_xy"] else np.zeros((0, 2), np.float32),
            handoff=np.array(s["handoff"], dtype=bool), ho_ok=np.array(s["ho_ok"], dtype=bool),
            ho_drop=np.array(s["ho_drop"], dtype=bool), churn=np.array(s["churn"], dtype=np.float32),
            rebuilt=np.array(s["rebuilt"], dtype=bool),
            snap_frame=np.array(sn["frame"], dtype=np.int32), snap_ptr=np.array(sn["ptr"], dtype=np.int64),
            snap_src=cat("src", (0,), np.int16), snap_dst=cat("dst", (0,), np.int16),
            snap_attr=cat("attr", (0, 4), np.float32), snap_pl=cat("pl", (0,), np.float32),
            snap_snr=cat("snr", (0,), np.float32),
        )
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{_slug(self.policy)}__seed{self.seed}__ep{self.ep_index}.npz"
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, meta=np.array(repr(meta)), **arrays)
        os.replace(tmp, path)
        self.written.append(str(path))


def make_recorder(cfg, spec, seed: int, splits, maps_dir) -> Optional[MapRecorder]:
    """The recorder of one (policy, seed) job, or None when map recording is off."""
    if maps_dir is None:
        return None
    wanted = representative_episodes(splits["test"], int(cfg.experiment.test_episodes))
    if not wanted:
        return None
    return MapRecorder(maps_dir, spec.name, seed, wanted, proposed=bool(spec.proposed))


# ------------------------------------------------------------------ loading
def load_run(path) -> Dict:
    """One npz as a dict with 'meta' parsed."""
    import ast
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != "meta"}
        d["meta"] = ast.literal_eval(str(z["meta"]))
    return d


def load_map_data(map_dir, log=None) -> Dict[str, Dict[str, Dict]]:
    """{layout: {policy: run}} for the lowest seed that has each (layout, policy); proposed policy first
    is handled by the plot functions through meta['proposed']. Map data of another schema version is
    skipped with one line."""
    out: Dict[str, Dict[str, Dict]] = {}
    skipped = 0
    for p in sorted(glob.glob(str(Path(map_dir) / "*.npz"))):
        try:
            r = load_run(p)
        except Exception:                                   # noqa: BLE001 - skip a damaged file
            continue
        m = r["meta"]
        if m.get("schema") != SCHEMA_VERSION:
            skipped += 1
            continue
        cur = out.setdefault(m["layout"], {}).get(m["policy"])
        if cur is None or m["seed"] < cur["meta"]["seed"]:
            out[m["layout"]][m["policy"]] = r
    if skipped and log is not None:
        log(f"maps: {skipped} map data file(s) skipped (another schema version)")
    return out


def _ordered(runs: Dict[str, Dict]) -> List[Dict]:
    """Proposed policy first, then the others in name order."""
    return sorted(runs.values(), key=lambda r: (not r["meta"]["proposed"], r["meta"]["policy"]))


def _world_run(runs: Dict[str, Dict]) -> Dict:
    """The world (positions, links, failures) is the same for every policy; take the proposed one."""
    return _ordered(runs)[0]


# ------------------------------------------------------------------ plotting helpers
def short_name(name: str) -> str:
    from evaluation.resultfigs import short_name as sn
    return sn(name)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "legend.fontsize": 7,
                         "axes.titlesize": 8.5, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    return plt


def _save(fig, out: Path, stem: str, dpi: int = 220, tight: bool = True) -> List[str]:
    """Write <stem>.png and <stem>.pdf. Each file goes to a temporary name first and is renamed only when
    both were drawn, so a failed save leaves no half pair behind."""
    out.mkdir(parents=True, exist_ok=True)
    tmp: List[tuple] = []
    try:
        for ext in ("png", "pdf"):
            p = out / f"{stem}.{ext}"
            t = out / f".{stem}.{os.getpid()}.tmp.{ext}"
            tmp.append((t, p))
            fig.savefig(t, format=ext, dpi=dpi if ext == "png" else None, bbox_inches="tight" if tight else None)
        for t, p in tmp:
            os.replace(t, p)
    finally:
        for t, _ in tmp:
            if t.exists():
                try:
                    t.unlink()
                except OSError:
                    pass
    return [str(p) for _, p in tmp]


def _frame_axes(ax, area: float, title: str = "", labels: bool = True):
    ax.set_xlim(-0.03 * area, 1.03 * area)
    ax.set_ylim(-0.03 * area, 1.03 * area)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, loc="left")
    if labels:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    ax.tick_params(length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _head(fig, title: str, handles, ncol: int, height_in: float, rect_right: float = 1.0, labels=None):
    """Title and one legend row above the panels, laid out in figure fractions so the gap stays small."""
    rows = int(np.ceil(len(handles) / max(1, ncol)))
    top = 1.0 - (0.44 + 0.19 * rows) / height_in
    fig.suptitle(title, y=1.0 - 0.06 / height_in, fontsize=9, va="top")
    fig.legend(handles=handles, labels=labels, loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5 * rect_right, 1.0 - 0.30 / height_in), handlelength=1.2, columnspacing=1.3)
    return top


def _snap_edges(run: Dict, k: int):
    a, b = int(run["snap_ptr"][k]), int(run["snap_ptr"][k + 1])
    return (run["snap_src"][a:b].astype(int), run["snap_dst"][a:b].astype(int), run["snap_attr"][a:b],
            run["snap_pl"][a:b], run["snap_snr"][a:b])


def _draw_links(ax, pos, src, dst, values, cmap, vmin, vmax, lw=0.9, alpha=0.9, zorder=1, extend=False):
    from matplotlib.collections import LineCollection
    if len(src) == 0:
        return None
    segs = np.stack([pos[src], pos[dst]], axis=1)
    lc = LineCollection(segs, array=np.asarray(values, dtype=float), cmap=cmap, linewidths=lw,
                        alpha=alpha, zorder=zorder)
    lc.set_clim(vmin, vmax)
    ax.add_collection(lc)
    return lc


def _draw_servers(ax, pos, is_mobile, failed, size=26, face=None, edge="#222222", zorder=3):
    """Static servers as squares, mobile gateways as circles; failed servers get a red cross.
    Returns nothing; the legend uses server_handles()."""
    live = ~failed
    for mob, mk in ((False, "s"), (True, "o")):
        a = (is_mobile == mob) & live
        if a.any():
            ax.scatter(pos[a, 0], pos[a, 1], s=size, marker=mk, c=(face[a] if face is not None else "#2a78d6"),
                       edgecolors=edge, linewidths=0.4, zorder=zorder)
    if failed.any():
        ax.scatter(pos[failed, 0], pos[failed, 1], s=size * 1.6, marker="x", c="#d62728", linewidths=1.4,
                   zorder=zorder + 1)


def server_handles(plt, with_color: bool = True):
    """Legend entries. with_color=False draws the server markers in neutral grey (maps whose servers are
    colored by a quantity, so a blue swatch would not match any marker)."""
    from matplotlib.lines import Line2D
    face = "#2a78d6" if with_color else "#8c8c8c"
    return [
        Line2D([], [], marker="s", ls="", mfc=face, mec="#222222", mew=0.4, ms=5, label="static server"),
        Line2D([], [], marker="o", ls="", mfc=face, mec="#222222", mew=0.4, ms=5, label="mobile gateway"),
        Line2D([], [], marker="x", ls="", mec="#d62728", mew=1.4, ms=5, label="failed"),
    ]


# ------------------------------------------------------------------ a. topology map
def plot_topology(data, out: Path, plt) -> List[str]:
    files: List[str] = []
    for layout, runs in data.items():
        r = _world_run(runs)
        m = r["meta"]
        S = len(r["snap_frame"])
        if S == 0:
            continue
        picks = sorted({0, S // 2, S - 1})
        H = 4.0
        fig, axes = plt.subplots(1, len(picks), figsize=(3.7 * len(picks) + 1.0, H), squeeze=False)
        lc = None
        for ax, k in zip(axes[0], picks):
            j = int(r["snap_frame"][k])
            pos = r["pos"][j].astype(float)
            src, dst, attr, _, _ = _snap_edges(r, k)
            lc = _draw_links(ax, pos, src, dst, attr[:, 0] if len(attr) else [], "viridis", 0.0, 1.0) or lc
            _draw_servers(ax, pos, r["is_mobile"], r["failed"][j])
            _frame_axes(ax, m["area"], f"t = {j * m['dt']:.0f} s  ({len(src)} links)")
        top = _head(fig, f"Topology, {layout} layout (episode {m['episode']}, 1 km x 1 km)",
                    server_handles(plt), 5, H, rect_right=0.93)
        fig.tight_layout(rect=(0, 0, 0.93, top))
        if lc is not None:
            cax = fig.add_axes([0.945, 0.2, 0.014, 0.55])
            fig.colorbar(lc, cax=cax).set_label("normalized link capacity (1 = 100 Mbit/s)")
        files += _save(fig, out, f"map_topology_{layout}")
        plt.close(fig)
    return files


# ------------------------------------------------------------------ b. allocation map
def panel_name(name: str, proposed: bool, width: int = 24) -> str:
    """Panel title: the paper short name, wrapped on word boundaries, never cut."""
    import textwrap
    base = short_name(name)
    if len(base) > 18 and base == name[:17] + ".":       # unknown long name: keep it whole, wrapped
        base = re.sub(r"\s*\([^)]*\)", "", name).strip() or name
    lines = textwrap.wrap(base + (" (proposed)" if proposed else ""), width=width) or [base]
    return "\n".join(lines[:2])


def plot_allocation(data, out: Path, plt) -> List[str]:
    """One panel per policy. Marker size and color: accepted requests of that server. One shared square-root
    color scale for all panels, so a single busy server (13 accepted) does not wash out the others."""
    from matplotlib.colors import PowerNorm
    from matplotlib.lines import Line2D
    files: List[str] = []
    for layout, runs in data.items():
        ordered = _ordered(runs)
        n = len(ordered)
        if n == 0:
            continue
        ncol = n if n <= 4 else (3 if n <= 9 else (4 if n <= 12 else 5))
        nrow = int(np.ceil(n / ncol))
        H = 3.35 * nrow + 0.85
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol + 1.0, H), squeeze=False)
        vmax = 1
        counts = []
        for r in ordered:
            c = np.bincount(r["act"][r["act"] >= 0].astype(int), minlength=r["meta"]["n"])
            counts.append(c)
            vmax = max(vmax, int(c.max()) if len(c) else 1)
        norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
        sc = None
        for idx, (r, c) in enumerate(zip(ordered, counts)):
            ax = axes[idx // ncol][idx % ncol]
            m = r["meta"]
            pos = r["pos"].astype(float).mean(axis=0)
            xy = r["src_xy"]
            ok = ~np.isnan(xy[:, 0])
            ax.scatter(xy[ok, 0], xy[ok, 1], s=5, c="#7a7a7a", alpha=0.5, linewidths=0, zorder=1)
            size = 22 + 170 * np.sqrt(c / vmax)
            fail = r["failed"].mean(axis=0) > 0.5       # down for most of the episode
            for mob, mk in ((False, "s"), (True, "o")):
                sel = (r["is_mobile"] == mob)
                if sel.any():
                    sc = ax.scatter(pos[sel, 0], pos[sel, 1], s=size[sel], c=c[sel], cmap="magma_r", norm=norm,
                                    marker=mk, edgecolors="#222222", linewidths=0.5, zorder=3)
            if fail.any():
                ax.scatter(pos[fail, 0], pos[fail, 1], s=60, marker="x", c="#d62728", linewidths=1.6, zorder=5)
            top_n = int(c.max()) if len(c) else 0
            _frame_axes(ax, m["area"], f"{panel_name(m['policy'], bool(m['proposed']))}\n"
                        f"{int(c.sum())} accepted, busiest server {top_n}", labels=False)
            ax.title.set_fontsize(7.5)
            ax.set_xticks([0, 500, 1000]); ax.set_yticks([0, 500, 1000])
        for idx in range(n, nrow * ncol):
            axes[idx // ncol][idx % ncol].axis("off")
        for ax in axes[-1]:
            if ax.axison:
                ax.set_xlabel("x (m)")
        for row in axes:
            if row[0].axison:
                row[0].set_ylabel("y (m)")
        extra = [Line2D([], [], marker="o", ls="", mfc="#7a7a7a", mec="none", ms=3, label="arrival point")]
        top = _head(fig, f"Allocation by policy, {layout} layout (episode {ordered[0]['meta']['episode']})",
                    server_handles(plt, with_color=False) + extra, 3, H, rect_right=0.93)
        fig.tight_layout(rect=(0, 0, 0.93, top))
        if sc is not None:
            cax = fig.add_axes([0.945, 0.25, 0.014, 0.5])
            cb = fig.colorbar(sc, cax=cax)
            cb.set_label("accepted requests per server\n(shared square-root scale; size follows color)")
            ticks = sorted({0, vmax} | {int(round(v)) for v in (vmax * np.array([0.1, 0.25, 0.5])) if v >= 1})
            cb.set_ticks(ticks)
        files += _save(fig, out, f"map_allocation_{layout}")
        plt.close(fig)
    return files


# ------------------------------------------------------------------ c. path loss and SNR map
def model_path_loss(d, m):
    d = np.maximum(np.asarray(d, dtype=float), m["d0"])
    return m["pl_ref_db"] + 10.0 * m["pl_exponent"] * np.log10(d / m["d0"])


def plot_pathloss(data, out: Path, plt) -> List[str]:
    files: List[str] = []
    for layout, runs in data.items():
        r = _world_run(runs)
        m = r["meta"]
        S = len(r["snap_frame"])
        if S == 0 or m.get("radio_model") != "log_distance":
            continue
        k = S // 2
        j = int(r["snap_frame"][k])
        pos = r["pos"][j].astype(float)
        src, dst, attr, pl, snr = _snap_edges(r, k)
        if len(src) == 0:
            continue
        H = 4.7
        fig = plt.figure(figsize=(12.6, H))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.6)
        axl, axs, axd = (fig.add_subplot(gs[0, i]) for i in range(3))
        # color range from the 3rd to the 99th percentile, so the colormap is used where the links are
        # (a few very short links would otherwise stretch the scale down to about 65 dB)
        lo, hi = (float(np.nanpercentile(pl, 3)), float(np.nanpercentile(pl, 99.5)))
        if not hi > lo:
            lo, hi = float(np.nanmin(pl)), float(np.nanmax(pl)) + 1e-6
        lc1 = _draw_links(axl, pos, src, dst, pl, "plasma", lo, hi)
        _draw_servers(axl, pos, r["is_mobile"], r["failed"][j], size=18)
        _frame_axes(axl, m["area"], f"(a) path loss, t = {j * m['dt']:.0f} s")
        fig.colorbar(lc1, ax=axl, fraction=0.046, pad=0.03, extend="min").set_label("path loss (dB)")
        risky = attr[:, 2] >= OUTAGE_LOSS
        # outage-prone links get a thin red halo underneath; the SNR color stays on top and readable
        lc2 = _draw_links(axs, pos, src, dst, snr, "RdYlGn", float(np.nanmin(snr)), float(np.nanmax(snr)),
                          lw=0.8, alpha=0.95, zorder=2)
        if risky.any():
            from matplotlib.collections import LineCollection
            axs.add_collection(LineCollection(np.stack([pos[src[risky]], pos[dst[risky]]], axis=1),
                                              colors="#d62728", linewidths=2.2, alpha=0.30, zorder=1))
        _draw_servers(axs, pos, r["is_mobile"], r["failed"][j], size=18)
        _frame_axes(axs, m["area"], f"(b) SNR; outage-prone links: {int(risky.sum())} of {len(src)}")
        fig.colorbar(lc2, ax=axs, fraction=0.046, pad=0.03).set_label("SNR (dB)")
        # (c) path-loss validation from every snapshot
        dd, pp = [], []
        for kk in range(S):
            jj = int(r["snap_frame"][kk])
            s_, d_, _, pl_, _ = _snap_edges(r, kk)
            if len(s_):
                p_ = r["pos"][jj].astype(float)
                dd.append(np.linalg.norm(p_[s_] - p_[d_], axis=1)); pp.append(pl_)
        dd, pp = np.concatenate(dd), np.concatenate(pp)
        grid = np.linspace(max(1.0, float(dd.min()) * 0.8), float(dd.max()) * 1.05, 120)
        mod = model_path_loss(grid, m)
        axd.scatter(dd, pp, s=5, c="#2a78d6", alpha=0.5, linewidths=0, label="sampled links", zorder=2)
        axd.plot(grid, mod, c="#0b0b0b", lw=1.3, label=f"model, exponent {m['pl_exponent']:g}", zorder=3)
        axd.fill_between(grid, mod - 2 * m["shadow_std_db"], mod + 2 * m["shadow_std_db"], color="#b5b4ad",
                         alpha=0.35, lw=0, label=f"model +/- 2 sigma (sigma = {m['shadow_std_db']:g} dB)", zorder=1)
        axd.set_xlabel("link distance (m)"); axd.set_ylabel("path loss (dB)")
        axd.set_title("(c) path-loss validation", loc="left")
        axd.legend(frameon=False, loc="lower right")
        axd.grid(alpha=0.25, lw=0.4)
        for s in ("top", "right"):
            axd.spines[s].set_visible(False)
        from matplotlib.lines import Line2D
        top = _head(fig, f"Path loss and SNR, {layout} layout (log-distance model with shadowing)",
                    server_handles(plt) + [Line2D([], [], color="#d62728", lw=2.2, alpha=0.30,
                    label=f"outage-prone (packet loss >= {OUTAGE_LOSS:.0%})")], 6, H)
        fig.subplots_adjust(left=0.05, right=0.985, bottom=0.14, top=top - 0.08)
        files += _save(fig, out, f"map_pathloss_{layout}")
        plt.close(fig)
    return files


# ------------------------------------------------------------------ d. mobility trace map
def plot_mobility(data, out: Path, plt) -> List[str]:
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    files: List[str] = []
    for layout, runs in data.items():
        r = _world_run(runs)
        m = r["meta"]
        pos = r["pos"].astype(float)                           # [T+1, N, 2]
        T = pos.shape[0] - 1
        tt = np.arange(T) * m["dt"]
        H = 5.2
        fig = plt.figure(figsize=(10.8, H))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.4)
        ax, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        mob = np.where(r["is_mobile"])[0]
        lc = None
        jump_m = JUMP_FRACTION * m["area"]
        n_jump = 0
        for i in mob:
            seg = np.stack([pos[:-1, i], pos[1:, i]], axis=1)
            # one segment per step; a step longer than jump_m (a wrap or a teleport, if the data ever held
            # one) is not drawn, so a long straight line in the map is always real movement
            ok = np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) <= jump_m
            n_jump += int((~ok).sum())
            lc = LineCollection(seg[ok], array=tt[ok], cmap="viridis", linewidths=0.6, alpha=0.55, zorder=1)
            lc.set_clim(0, tt[-1] if T else 1)
            ax.add_collection(lc)
        halo = [pe.withStroke(linewidth=1.8, foreground="white")]
        st = np.where(~r["is_mobile"])[0]
        if len(st):
            ax.scatter(pos[0, st, 0], pos[0, st, 1], s=46, marker="s", c="#0b0b0b", edgecolors="white",
                       linewidths=0.8, zorder=4)
        if len(mob):
            ax.scatter(pos[0, mob, 0], pos[0, mob, 1], s=20, marker="o", facecolors="white",
                       edgecolors="#0b0b0b", linewidths=0.9, zorder=4)
            ax.scatter(pos[-1, mob, 0], pos[-1, mob, 1], s=34, marker="^", c="#0b0b0b", edgecolors="white",
                       linewidths=0.7, zorder=4)
        fl = np.where(r["failed"].any(axis=0))[0]
        if len(fl):                                        # where each server was when it first failed
            first = r["failed"][:, fl].argmax(axis=0)
            ax.scatter(pos[first, fl, 0], pos[first, fl, 1], s=46, marker="x", c="#d62728", linewidths=1.5,
                       zorder=5, path_effects=halo)
        okx = ~np.isnan(r["src_xy"][:, 0])
        hs = r["ho_ok"] & okx
        hd = r["ho_drop"] & okx
        ax.scatter(r["src_xy"][hs, 0], r["src_xy"][hs, 1], s=36, marker="D", c="#1baf7a", edgecolors="#0b0b0b",
                   linewidths=0.5, zorder=6)
        ax.scatter(r["src_xy"][hd, 0], r["src_xy"][hd, 1], s=40, marker="X", c="#d62728", edgecolors="#0b0b0b",
                   linewidths=0.5, zorder=6)
        _frame_axes(ax, m["area"], f"(a) trajectories of {len(mob)} mobile gateways")
        if lc is not None:
            fig.colorbar(lc, ax=ax, fraction=0.046, pad=0.03).set_label("time (s)")
        # (b) link churn per rebuild and handoff events over time
        reb = r["rebuilt"]
        axc.vlines(tt[reb], 0, r["churn"][reb], color="#2a78d6", lw=1.4, label="link churn at a rebuild")
        top = max(0.05, float(r["churn"].max()) * 1.25) if T else 1.0
        axc.scatter(tt[r["ho_ok"]], np.full(int(r["ho_ok"].sum()), top * 0.93), marker="D", s=18, c="#1baf7a",
                    edgecolors="#0b0b0b", linewidths=0.3, label="handoff re-allocated", zorder=3)
        axc.scatter(tt[r["ho_drop"]], np.full(int(r["ho_drop"].sum()), top * 0.93), marker="X", s=22, c="#d62728",
                    edgecolors="#0b0b0b", linewidths=0.3, label="handoff dropped", zorder=3)
        axc.set_ylim(0, top)
        axc.set_xlabel("time (s)"); axc.set_ylabel("link churn (share of links changed)")
        axc.set_title("(b) link churn and handoff events", loc="left")
        axc.set_xlim(0, max(T * m["dt"], 1.0))
        axc.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=6.5)
        axc.grid(alpha=0.25, lw=0.4)
        for s in ("top", "right"):
            axc.spines[s].set_visible(False)
        handles = [Line2D([], [], marker="s", ls="", mfc="#0b0b0b", mec="white", ms=5, label="static server"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec="#0b0b0b", ms=5, label="gateway start"),
                   Line2D([], [], marker="^", ls="", mfc="#0b0b0b", mec="white", ms=5, label="gateway end"),
                   Line2D([], [], marker="x", ls="", mec="#d62728", mew=1.4, ms=5, label="failed server"),
                   Line2D([], [], marker="D", ls="", mfc="#1baf7a", mec="#0b0b0b", mew=0.4, ms=5,
                          label="handoff re-allocated"),
                   Line2D([], [], marker="X", ls="", mfc="#d62728", mec="#0b0b0b", mew=0.4, ms=5,
                          label="handoff dropped")]
        top = _head(fig, f"Mobility trace, {layout} layout (episode {m['episode']}, {m['steps']} steps; "
                    "x: server where it first failed)", handles, 6, H)
        fig.subplots_adjust(left=0.07, right=0.97, bottom=0.16, top=top - 0.08)
        fig.text(0.07, 0.012, "Lines join the position of each gateway at consecutive steps (1 s); a straight run is "
                 "movement at constant heading." + (f" {n_jump} jump(s) over {jump_m:.0f} m not drawn." if n_jump else ""),
                 fontsize=6.5, color="#52514e", ha="left", va="bottom")
        files += _save(fig, out, f"map_mobility_{layout}")
        plt.close(fig)
    return files


# ------------------------------------------------------------------ entry points
def plot_maps(results_dir, log=print) -> List[str]:
    """All four map types from <results>/map_data/ into <results>/maps/. Returns the files written."""
    res = Path(results_dir)
    mdir = res / "map_data"
    if not mdir.is_dir() or not glob.glob(str(mdir / "*.npz")):
        log("maps: no map_data found, skipped")
        return []
    data = load_map_data(mdir, log)
    if not data:
        log("maps: no map data of this build's schema, skipped")
        return []
    plt = _mpl()
    files: List[str] = []
    for fn in (plot_topology, plot_allocation, plot_pathloss, plot_mobility):
        try:
            files += fn(data, res / "maps", plt)
        except Exception as exc:                               # noqa: BLE001 - one map must not stop the rest
            log(f"maps: {fn.__name__} skipped ({type(exc).__name__}: {exc})")
    return files


def plot_all(results_dir, log=print, maps: bool = True, figures: bool = True) -> Dict[str, List[str]]:
    """Map plots and result figures for a result folder. Never raises: a missing matplotlib or any plotting
    error prints one line and returns what was made. Reads saved files only, so no result can change.
    The returned dict also lists 'skipped': one message per map type or figure that was not drawn, so a
    caller can tell a complete set from a partial one. Every file pair (PNG and
    PDF) is written whole or not at all, also after Ctrl-C."""
    out: Dict[str, List[str]] = {"maps": [], "figures": [], "skipped": []}

    def note(msg):
        if "skipped" in msg or "stopped" in msg:
            out["skipped"].append(msg)
        log(msg)

    try:
        import matplotlib  # noqa: F401
    except Exception:                                           # noqa: BLE001
        note("plots: matplotlib is not installed; skipped (all CSV results are intact; "
             "pip install matplotlib, then run again)")
        return out
    try:
        if maps:
            out["maps"] = plot_maps(results_dir, log=note)
        if figures:
            from evaluation.resultfigs import make_result_figures
            out["figures"] = make_result_figures(results_dir, log=note)
        n = len(out["maps"]) + len(out["figures"])
        log(f"plots: {n} files -> {Path(results_dir)}/maps/ and {Path(results_dir)}/figures/" if (maps and figures) else f"plots: {n} files written under {Path(results_dir)}/")
    except KeyboardInterrupt:
        note("plots: interrupted, skipped the rest (finished files are complete; CSV results intact; "
             "rerun)")
    except Exception as exc:                                    # noqa: BLE001
        note(f"plots: skipped ({type(exc).__name__}: {exc}); all CSV results are intact")
    return out
