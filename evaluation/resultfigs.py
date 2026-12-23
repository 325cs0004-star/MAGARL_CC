"""Journal-style result figures drawn from a result folder .

Reads <results>/summary.csv and timeseries.csv only (means already computed), so no result can change,
and writes fig_overall, fig_layouts, fig_scale, fig_episode and fig_routing as PDF and PNG into
<results>/figures/. Generic over whatever policies the files hold (own9, own11, letter15 or a subset):
no policy name is required, unknown names get a fallback style and a trimmed short name, and a figure
whose columns are missing is skipped with a one-line note. Style follows the paper figures: 6.9 in wide,
serif 8 pt, the same palette, markers and hatches, the proposed policy first and slightly heavier.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

INK, MUTED, GRID, OTHER = "#0b0b0b", "#52514e", "#e4e3df", "#b5b4ad"
WIDTH = 6.9

# name -> (colour, marker, hatch): the colour follows the policy in every figure
STYLE: Dict[str, Tuple[str, str, str]] = {
    "MAGARL GAT+GRU+DSAC+CLPP": ("#2a78d6", "o", ""),
    "GAT+DSAC": ("#eb6834", "s", "//"),
    "NodeRanking": ("#1baf7a", "^", "\\\\"),
    "Hybrid GAT+PPO+NodeRankingPrior": ("#eda100", "D", ".."),
    "Intell-Per-IoT (PG, typed attrs)": ("#e87ba4", "v", "xx"),
    "Greedy": ("#008300", "P", "--"),
}
FALLBACK = [("#7a4fd0", "X", "++"), ("#13a5b5", "<", "oo"), ("#a35a2a", ">", "||"), ("#6b7f1a", "h", "||"),
            ("#c43c3c", "p", "OO"), ("#4a4a8a", "*", "//"), ("#8a8a2a", "8", "\\\\"), ("#2a8a6a", "d", "..")]
SHORT = {
    "MAGARL GAT+GRU+DSAC+CLPP": "MAGARL", "Hybrid GAT+PPO+NodeRankingPrior": "Hybrid GAT+PPO+NR",
    "RL-IoT (PG, fixed attrs)": "RL-IoT (PG)", "GAT+GRU+PPO (previous proposal)": "GAT+GRU+PPO",
    "Intell-Per-IoT (PG, typed attrs)": "Intell-Per-IoT (PG)", "GAT+PPO+Masking+Reward": "GAT+PPO",
    "ShortestPath+BestFit": "SP+BestFit", "MobilityAware(rule)": "MobilityAware",
}
FAMILY_LABEL = {"dsac": "SAC variants", "ppo": "PPO", "pg": "Policy gradient", "heuristic": "Rules"}
FAMILY_STYLE = {"MAGARL": ("#2a78d6", "o"), "dsac": ("#eb6834", "s"), "ppo": ("#eda100", "D"),
                "pg": ("#e87ba4", "v"), "heuristic": ("#1baf7a", "^")}
LAYOUT_ORDER = ["uniform", "clustered", "grid", "corridor"]


def short_name(name: str) -> str:
    if name in SHORT:
        return SHORT[name]
    s = re.sub(r"\s*\([^)]*\)", "", name).strip() or name
    return s if len(s) <= 18 else s[:17] + "."


class Style:
    """Colour, marker and hatch per policy; known names keep their paper style, others cycle."""

    def __init__(self, models: List[str]):
        self.map: Dict[str, Tuple[str, str, str]] = {}
        spare = iter(FALLBACK * 3)
        for m in models:
            self.map[m] = STYLE.get(m) or next(spare)

    def __getitem__(self, m):
        return self.map[m]


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not Path(path).is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _rcparams(plt):
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "legend.fontsize": 7.5,
                         "axes.titlesize": 8, "pdf.fonttype": 42, "hatch.linewidth": 0.4,
                         "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.6})


def _clean(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def _save(fig, out: Path, stem: str) -> List[str]:
    from evaluation.mapplots import _save as save_pair      # PNG and PDF are written whole or not at all
    return save_pair(fig, out, stem, dpi=200, tight=False)


def _err(r, col):
    """Standard deviation over seeds that belongs to a mean column; None when absent, zero or one seed."""
    for a, b in (("_mean_mean", "_mean_std"), ("_mean", "_std")):
        if col.endswith(a):
            v = _num(r.get(col[: -len(a)] + b))
            return v if v == v and v > 0 else None
    return None


def _hatch(h: str) -> str:
    """Half the hatch density of the paper style: fewer, wider lines read better at paper width."""
    return h[: max(1, len(h) // 2)] if h else h


def _order(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Proposed policy first, then the others by reward."""
    def key(r):
        prop = str(r.get("proposed", "")).lower() == "true"
        return (not prop, -_num(r.get("test_reward_mean_mean", 0)))
    return sorted(rows, key=key)


def _legend_rows(n: int, per_row: int = 6) -> int:
    return int(np.ceil(n / per_row))


def _top_legend(fig, handles, labels, n, per_row=6):
    fig.legend(handles, labels, loc="upper center", ncol=min(n, per_row), frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.0)


# ------------------------------------------------------------------ figures
def fig_overall(rows, st, plt):
    xs, ys = "test_acceptance_ratio_mean", "test_reward_mean_mean"
    if not all(xs in r and ys in r for r in rows):
        return None, "fig_overall: columns missing"
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    seen = {}
    pts = []
    for r in rows:
        fam = "MAGARL" if str(r.get("proposed", "")).lower() == "true" else str(r.get("family", "other"))
        col, mk = FAMILY_STYLE.get(fam, (OTHER, "o"))
        x, y = _num(r[xs]), _num(r[ys])
        ex, ey = _err(r, xs), _err(r, ys)
        if ex or ey:                                      # mean +/- 1 sd over seeds (absent in a one-seed run)
            ax.errorbar(x, y, xerr=ex, yerr=ey, fmt="none", ecolor=col, elinewidth=0.7, capsize=1.5, alpha=0.7,
                        zorder=2)
        sc = ax.scatter(x, y, s=46 if fam == "MAGARL" else 30, c=col, marker=mk, edgecolors="white",
                        linewidths=0.4, zorder=3)
        seen.setdefault(fam, sc)
        pts.append((x, y, r["model"], fam))
    xv = [p[0] for p in pts]; yv = [p[1] for p in pts]
    px = 0.12 * (max(xv) - min(xv) + 1e-6); py = 0.12 * (max(yv) - min(yv) + 1e-6)
    ax.set_xlim(min(xv) - px, max(xv) + px); ax.set_ylim(min(yv) - py, max(yv) + py)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    # greedy label placement: the proposed policy first, each label takes the first of eight offsets
    # whose box overlaps no placed label and no point
    rend = fig.canvas.get_renderer()
    placed, cand = [], [(9, 7, "left", "bottom"), (9, -7, "left", "top"), (-9, 7, "right", "bottom"),
                        (-9, -7, "right", "top"), (0, 13, "center", "bottom"), (0, -13, "center", "top"),
                        (14, 0, "left", "center"), (-14, 0, "right", "center"),
                        (18, 14, "left", "bottom"), (18, -14, "left", "top"), (-18, 14, "right", "bottom"),
                        (-18, -14, "right", "top")]
    leader = dict(arrowstyle="-", color=OTHER, lw=0.5, shrinkA=0, shrinkB=2)       # ties each label to its marker
    pix = ax.transData.transform(np.array([[p[0], p[1]] for p in pts]))
    for i in sorted(range(len(pts)), key=lambda i: (pts[i][3] != "MAGARL", i)):
        x, y, name, fam = pts[i]
        best = None
        for dx, dy, ha, va in cand:
            t = ax.annotate(short_name(name), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=6.5, color=INK if fam == "MAGARL" else MUTED,
                            fontweight="bold" if fam == "MAGARL" else "normal")
            bb = t.get_window_extent(rend).expanded(1.05, 1.15)
            fb = fig.bbox
            hit = bb.x1 > ax.bbox.x1 + 8 or bb.x0 < fb.x0 or any(bb.overlaps(o) for o in placed) or any(
                bb.x0 <= q[0] <= bb.x1 and bb.y0 <= q[1] <= bb.y1 for j, q in enumerate(pix) if j != i)
            if not hit:
                best = (t, bb, dx, dy); break
            t.remove()
        if best is None:                                  # crowded: keep the first offset
            dx, dy, ha, va = cand[0]
            t = ax.annotate(short_name(name), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=6.5, color=INK if fam == "MAGARL" else MUTED)
            best = (t, t.get_window_extent(rend), dx, dy)
        placed.append(best[1])
        ax.annotate("", (x, y), xytext=(best[2], best[3]), textcoords="offset points", arrowprops=leader, zorder=2)
    ax.set_xlabel("Admission ratio (accepted share of requests)"); ax.set_ylabel("Mean reward per step")
    _clean(ax)
    labels = [("MAGARL" if k == "MAGARL" else FAMILY_LABEL.get(k, k)) for k in seen]
    _top_legend(fig, list(seen.values()), labels, len(seen), 5)
    return fig, None


def fig_layouts(rows, st, plt):
    pat = re.compile(r"^test_place_(\w+)_reward_mean_mean$")
    lay = [m.group(1) for c in rows[0] for m in [pat.match(c)] if m]
    lay = [l for l in LAYOUT_ORDER if l in lay] + [l for l in lay if l not in LAYOUT_ORDER]
    lay = [l for l in lay if any(not np.isnan(_num(r.get(f"test_place_{l}_reward_mean_mean"))) for r in rows)]
    if not lay:
        return None, "fig_layouts: no per-layout columns"
    n = len(rows)
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    hs = []
    for j, r in enumerate(rows):
        col, mk, ht = st[r["model"]]
        vals = [_num(r.get(f"test_place_{l}_reward_mean_mean")) for l in lay]
        errs = [_err(r, f"test_place_{l}_reward_mean_mean") or 0.0 for l in lay]
        h = ax.bar(np.arange(len(lay)) + (j - (n - 1) / 2) * w, vals, w * 0.92, color=col, hatch=_hatch(ht),
                   edgecolor="white", linewidth=0.3, yerr=errs if any(errs) else None,
                   error_kw=dict(elinewidth=0.6, capsize=1, ecolor=MUTED))
        hs.append(h)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(range(len(lay))); ax.set_xticklabels([l.capitalize() for l in lay])
    ax.set_ylabel("Mean reward per step"); _clean(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.07 * _legend_rows(n)))
    _top_legend(fig, hs, [short_name(r["model"]) for r in rows], n)
    return fig, None


def fig_scale(rows, st, plt, trained: int = 60):
    sizes = sorted({int(m.group(1)) for c in rows[0] for m in [re.match(r"^tx(\d+)_reward_mean_mean$", c)] if m})
    if not sizes:
        return None, "fig_scale: no tx columns (held-out sizes not scored)"
    xs = sorted(set(sizes) | {trained})
    panels = [("reward_mean", "(a) Reward per step"), ("acceptance_ratio", "(b) Admission ratio"),
              ("mobility_stability_mean", "(c) Route stability"), ("handoff_success_rate", "(d) Handoff success")]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 2.3))
    hs = []
    n = len(rows)
    step = 0.012 * (max(xs) - min(xs))                   # policies that give the same value would hide one another:
    for ax, (c, title) in zip(axes, panels):             # each is shifted a hair along x (ticks stay at the sizes)
        ax.axvline(trained, color=GRID, lw=0.8, zorder=0)
        for j, r in enumerate(rows):
            col, mk, _ = st[r["model"]]
            y = [_num(r.get(f"test_{c}_mean" if x == trained else f"tx{x}_{c}_mean")) for x in xs]
            prop = str(r.get("proposed", "")).lower() == "true"
            dx = (j - (n - 1) / 2) * step
            ln, = ax.plot([x + dx for x in xs], y, color=col, marker=mk, ms=3.5, lw=1.5 if prop else 1.0,
                          mec="white", mew=0.3, alpha=0.95, zorder=3 if prop else 2)
            if ax is axes[0]:
                hs.append(ln)
        ax.set_xticks(xs); ax.set_xticklabels([f"{x}\ntrained" if x == trained else str(x) for x in xs])
        ax.set_title(title, loc="left"); ax.set_xlabel("Servers per topology"); _clean(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.07 * _legend_rows(len(rows))))
    _top_legend(fig, hs, [short_name(r["model"]) for r in rows], len(rows))
    return fig, None


def fig_episode(rows, series, st, plt):
    if not series or not all(k in series[0] for k in ("reward_mean", "acceptance_ratio", "bin")):
        return None, "fig_episode: timeseries.csv missing or without reward/admission columns"
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    hs = []
    for ax, (c, title, yl) in zip(axes, [("reward_mean", "(a) Running reward", "Mean reward so far"),
                                          ("acceptance_ratio", "(b) Running admission", "Admission so far")]):
        for r in rows:
            pts: Dict[float, List[float]] = {}
            for s in series:
                if s["model"] == r["model"]:
                    pts.setdefault(_num(s.get("episode_fraction", s["bin"])), []).append(_num(s[c]))
            if not pts:
                continue
            x = sorted(pts)
            col, mk, _ = st[r["model"]]
            prop = str(r.get("proposed", "")).lower() == "true"
            mu = np.array([np.mean(pts[k]) for k in x])
            sd = np.array([np.std(pts[k]) for k in x])
            if np.any(sd > 0):                               # spread over seeds; none in a one-seed run
                ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0, zorder=1)
            ln, = ax.plot(x, mu, color=col, marker=mk, ms=3, lw=1.5 if prop else 1.0, mec="white", mew=0.3,
                          zorder=2)
            if ax is axes[0]:
                hs.append((ln, r["model"]))
        ax.set_title(title, loc="left"); ax.set_xlabel("Episode fraction (running value)")
        ax.set_ylabel(yl); ax.set_xlim(0, 1.03); _clean(ax)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.07 * _legend_rows(len(hs))))
    _top_legend(fig, [h for h, _ in hs], [short_name(m) for _, m in hs], len(hs))
    return fig, None


def _panels(rows, st, plt, panels, stem, note=None):
    """panels: (column, title, y-axis label, bounded share). Bars carry the mean and, with several seeds,
    one standard deviation. A bar of exactly 0 is labeled "0" (the policy has no such action), so an empty
    slot is never mistaken for missing data. Shares get headroom above 1 so no bar touches the frame."""
    ok = [p for p in panels if all(p[0] in r for r in rows)]
    if not ok:
        return None, f"{stem}: columns missing"
    fig, axes = plt.subplots(1, len(ok), figsize=(WIDTH, 2.4), squeeze=False)
    n = len(rows)
    hs = []
    for ax, (c, t, yl, share) in zip(axes[0], ok):
        vals = [_num(r[c]) for r in rows]
        errs = [_err(r, c) or 0.0 for r in rows]
        top = max([v + e for v, e in zip(vals, errs) if v == v] + [1e-9])
        top = max(top, 1.0) if (share and top > 0.9) else top      # near 1: keep the frame at 1.0 plus headroom
        for j, r in enumerate(rows):
            col, mk, ht = st[r["model"]]
            h = ax.bar(j, vals[j], 0.8, color=col, hatch=_hatch(ht), edgecolor="white", linewidth=0.3,
                       yerr=errs[j] if errs[j] else None, error_kw=dict(elinewidth=0.6, capsize=1, ecolor=MUTED))
            if vals[j] == 0:
                ax.text(j, 0, "0", ha="center", va="bottom", fontsize=6, color=MUTED)
            if ax is axes[0][0]:
                hs.append(h)
        ax.set_ylim(0, top * 1.12)
        ax.set_xticks([]); ax.set_title(t, loc="left", fontsize=7); ax.set_ylabel(yl, fontsize=7); _clean(ax)
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1 - 0.07 * _legend_rows(n)), w_pad=1.0)
    _top_legend(fig, hs, [short_name(r["model"]) for r in rows], n)
    if note:
        fig.text(0.01, 0.01, note, fontsize=6.3, color=MUTED, ha="left", va="bottom")
    skipped = len(panels) - len(ok)
    return fig, (f"{stem}: {skipped} panel(s) skipped, columns missing" if skipped else None)


def fig_routing(rows, st, plt):
    return _panels(rows, st, plt, [
        ("test_path_hops_mean_mean", "(a) Path length", "hops per request", False),
        ("test_migration_hops_mean_mean", "(b) Migration", "migration hops per request", False),
        ("test_sla_violation_rate_mean", "(c) Delay SLA", "share of requests", True),
        ("test_wireless_sla_violation_rate_mean", "(d) Radio SLA", "share of requests", True),
        ("test_handoff_drop_rate_mean", "(e) Handoff drops", "share of handoffs", True)], "fig_routing",
        note="A bar labeled 0 is a policy that never takes that action (no migration); "
             "a bar at 1.0 in (e) is a policy that drops every handoff.")


def _trained_size(res: Path) -> int:
    """The size the policies were trained on: first data.node_sizes entry of resolved_config.yaml (read
    with PyYAML, or as plain text when PyYAML is missing); 60 only when the file is absent."""
    path = res / "resolved_config.yaml"
    try:
        import yaml
        cfg = yaml.safe_load(open(path))
        sizes = cfg["data"]["node_sizes"]
        return int(sizes[0] if isinstance(sizes, (list, tuple)) else sizes)
    except Exception:                                            # noqa: BLE001
        pass
    try:
        m = re.search(r"^\s*node_sizes:\s*\n\s*-\s*(\d+)", open(path).read(), re.M)
        if m:
            return int(m.group(1))
    except Exception:                                            # noqa: BLE001
        pass
    return 60


def make_result_figures(results_dir, log=print, out_dir=None) -> List[str]:
    """Write the five figures into <results>/figures/ (or out_dir). Returns the files written; a figure
    that cannot be drawn is skipped with one line."""
    res = Path(results_dir)
    rows = read_csv(res / "summary.csv")
    if not rows:
        log("figures: summary.csv missing or empty, skipped")
        return []
    from evaluation.mapplots import _mpl
    plt = _mpl()
    _rcparams(plt)
    rows = _order(rows)
    st = Style([r["model"] for r in rows])
    series = read_csv(res / "timeseries.csv")
    out = Path(out_dir) if out_dir else res / "figures"
    jobs = [("fig_overall", lambda: fig_overall(rows, st, plt)), ("fig_layouts", lambda: fig_layouts(rows, st, plt)),
            ("fig_scale", lambda: fig_scale(rows, st, plt, _trained_size(res))),
            ("fig_episode", lambda: fig_episode(rows, series, st, plt)),
            ("fig_routing", lambda: fig_routing(rows, st, plt))]
    files: List[str] = []
    for stem, fn in jobs:
        try:
            fig, note = fn()
        except Exception as exc:                                 # noqa: BLE001
            log(f"figures: {stem} skipped ({type(exc).__name__}: {exc})")
            continue
        if note:
            log(f"figures: {note}")
        if fig is not None:
            files += _save(fig, out, stem)
            plt.close(fig)
    return files
