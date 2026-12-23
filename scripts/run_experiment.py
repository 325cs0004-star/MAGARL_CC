#!/usr/bin/env python3
"""Stage 3 of the pipeline: train on `train`, select on `val`, report on `test`.

    python scripts/run_experiment.py --smoke
    python scripts/run_experiment.py --seeds 42 43 44 45 46 --workers 8
"""
from __future__ import annotations
import argparse, csv, fnmatch, sys, time
from pathlib import Path
from typing import Dict, List
import yaml
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import describe_device, load_config, parse_override, resolve_device, set_by_path  # noqa: E402
from evaluation.checkpoints import resolve_checkpoint_dir                                      # noqa: E402
from evaluation.registry import PROPOSED_NAME, all_specs                                      # noqa: E402
from evaluation.runner import load_all_splits, run_variant                                    # noqa: E402
from evaluation.stats import aggregate, compare_against                                       # noqa: E402

METRICS = ["reward_mean", "acceptance_ratio", "feasible_normalized_acceptance",
           "invalid_action_ratio", "handoff_success_rate", "handoff_drop_rate",
           "handoff_request_count", "handoff_offered_count", "handoff_feasible_count",
           "handoff_reallocated_count",
           "mobility_stability_mean", "backup_redundancy_mean", "topology_adapt_rate",
           "restore_steps_mean", "migration_hops_mean", "recovery_allocation_rate",
           "delay_mean", "path_latency_mean", "sla_violation_rate",
           "wireless_sla_violation_rate", "end_to_end_packet_loss_mean",
           "mean_link_path_loss_db", "mean_link_snr_db",
           "radio_outage_rate",
           "load_balance_jain", "link_churn_mean", "cpu_utilization",
           "storage_utilization", "link_bandwidth_demand", "failed_fraction",
           "revenue_to_cost_mean", "path_hops_mean",
           "arrival_ratio",
           "night_acceptance_ratio", "day_acceptance_ratio",
           "served_ratio", "served_after_admission", "new_arrival_count", "new_admitted_count",
           "served_count", "dropped_after_admission_count", "expired_after_admission_count",
           "ongoing_at_end_count", "displaced_arrival_count"]
# Robustness across topology structure, reported per placement family rather than
# pooled away into one mean.
PLACEMENTS = ("uniform", "clustered", "grid", "corridor")
METRICS += [f"place_{f}_{m}" for f in PLACEMENTS
            for m in ("reward_mean", "acceptance_ratio", "served_ratio", "mobility_stability_mean",
                      "revenue_to_cost_mean")]
# Scalability probes carry their own prefix -- they are not test-split metrics.
TRANSFER_METRICS = ("reward_mean", "acceptance_ratio", "served_ratio", "mobility_stability_mean",
                    "revenue_to_cost_mean", "handoff_success_rate")
REPORT = [f"test_{m}" for m in METRICS] + ["val_reward_mean"]
HEADLINE = [("test_reward_mean", "Test Rwd", "+.4f"), ("val_reward_mean", "Val Rwd", "+.4f"),
            ("test_acceptance_ratio", "Admit", ".3f"),
            ("test_served_ratio", "Served", ".3f"),
            ("test_handoff_success_rate", "Handoff", ".3f"),
            ("test_mobility_stability_mean", "MobStab", ".3f"),
            ("test_revenue_to_cost_mean", "Rev/Cost", ".3f"),
            ("test_delay_mean", "Delay", ".3f"),
            ("test_end_to_end_packet_loss_mean", "E2E Loss", ".3f")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-steps", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-plots", action="store_true",
                   help="do not record map data or draw the maps and result figures (experiment.map_plots=false)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    return p.parse_args()


def build_cfg(a):
    cfg = load_config()
    for it in a.set:
        k, v = parse_override(it); set_by_path(cfg, k, v)
    if a.device: cfg["device"] = a.device
    if a.train_steps is not None: cfg["experiment"]["train_steps"] = int(a.train_steps)
    if a.seeds is not None: cfg["experiment"]["seeds"] = list(a.seeds)
    if a.out_dir: cfg["experiment"]["out_dir"] = a.out_dir
    if a.no_plots: cfg["experiment"]["map_plots"] = False
    if a.smoke:
        cfg["experiment"].update({"train_steps": 400, "seeds": [0], "val_episodes": 1, "test_episodes": 2})
        cfg["ppo"].update({"rollout_steps": 128, "minibatch_size": 32})
        cfg["dsac"].update({"min_replay_size": 64, "batch_size": 16})
    return cfg


def write_csv(path: Path, rows: List[Dict]):
    if not rows: return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def write_result_set(cfg, rows: List[Dict], out: Path):
    """per_seed_results.csv, summary.csv, significance_vs_proposed.csv and timeseries.csv from the
    result rows. Used by a training run and by the replay of checkpoints (v3), so both write the
    same columns. Returns the summary rows, or None when every job failed (only the per-seed file
    is written then)."""
    # Trajectories travel on the rows; lift them off before anything writes CSV.
    series: List[Dict] = []
    for r in rows:
        for pt in r.pop("_timeseries", None) or []:
            series.append({"model": r["model"], "family": r.get("family", ""),
                           "seed": r["seed"], **pt})

    ok = [r for r in rows if "test_reward_mean" in r]
    if not ok:
        write_csv(out / "per_seed_results.csv", rows)
        return None

    report = list(REPORT)
    for size in (int(x) for x in (getattr(cfg.data, "transfer_node_sizes", None) or [])):
        report += [f"tx{size}_{m}" for m in TRANSFER_METRICS]
    # Second view: every metric again with MAGARL's provisions on (failover and mobility relief).
    if any(k.startswith("prov_") for r in ok for k in r):
        report += [f"prov_{m}" for m in METRICS]
    summary = aggregate(ok, report)
    tests = compare_against(ok, PROPOSED_NAME, metric="test_reward_mean") \
        if any(r["model"] == PROPOSED_NAME for r in ok) else []
    write_csv(out / "per_seed_results.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "significance_vs_proposed.csv", tests)
    write_csv(out / "timeseries.csv", series)
    return summary


def _one(cfg, spec, seed, splits, steps, show=True, log=print, par=False, ckpt=None, maps=None):
    try:
        return run_variant(cfg, spec, seed, splits, steps, log=log, show_progress=show, parallel=par,
                           checkpoint_dir=ckpt, maps_dir=maps)
    except Exception as e:
        print(f"  {spec.name:<38} seed={seed} FAILED: {type(e).__name__}: {e}")
        return {"model": spec.name, "family": spec.family, "seed": seed,
                "status": f"{type(e).__name__}: {e}"}


def _worker(cfg, spec, seed, splits, steps, threads, ckpt=None, maps=None):
    import torch as t
    t.set_num_threads(max(1, int(threads)))
    return _one(cfg, spec, seed, splits, steps, show=True, log=lambda *a, **k: None, par=True, ckpt=ckpt,
                maps=maps)


def main() -> int:
    a = parse_args(); cfg = build_cfg(a)
    import torch
    device = resolve_device(str(cfg.device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        torch.set_num_threads(max(1, int(cfg.experiment.torch_threads)))
    print(f"device: {describe_device(device)}")

    splits = load_all_splits(cfg)
    print(f"dataset: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} episodes")

    specs = all_specs(cfg)
    if a.models:
        specs = [s for s in specs if any(fnmatch.fnmatch(s.name, p) for p in a.models)]
    seeds = list(cfg.experiment.seeds)
    steps = int(cfg.experiment.train_steps)
    out = Path(cfg.experiment.out_dir)
    if not out.is_absolute(): out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    # The channel model changes the observation distribution and all downstream
    # results. Persist the fully resolved configuration beside every result set
    # so a reported path-loss experiment can be reproduced exactly.
    with open(out / "resolved_config.yaml", "w") as fh:
        yaml.safe_dump(dict(cfg), fh, sort_keys=False)

    # v3: trained agents are saved before they are evaluated (evaluation/checkpoints.py), so a run
    # can be replayed under other evaluation switches without retraining (scripts/replay_checkpoints.py).
    ckpt = resolve_checkpoint_dir(cfg, out, ROOT)
    if ckpt is not None:
        ckpt.mkdir(parents=True, exist_ok=True)
        print(f"checkpoints -> {ckpt}/")
    # v4: map data of the representative test episodes are recorded during evaluation (observe-only), the
    # maps and result figures are drawn after the result files (evaluation/mapplots.py, resultfigs.py)
    plots_on = bool(getattr(cfg.experiment, "map_plots", True))
    maps = out / "map_data" if plots_on else None
    if maps is not None and maps.is_dir():
        for old in maps.glob("*.npz"):          # leftovers of an earlier run in this folder
            old.unlink()
    jobs = [(s, sd) for sd in seeds for s in specs]
    workers = max(1, int(a.workers))
    print(f"{len(specs)} models x {len(seeds)} seeds = {len(jobs)} runs | {steps} train steps "
          f"| eval: {cfg.experiment.val_episodes} val / {cfg.experiment.test_episodes} test | {workers} worker(s)")
    t0 = time.time(); rows: List[Dict] = []

    if workers == 1:
        for spec, sd in jobs:
            rows.append(_one(cfg, spec, sd, splits, steps, ckpt=ckpt, maps=maps))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        per = max(1, torch.get_num_threads() // workers) if device.type == "cpu" else 1
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            futs = {pool.submit(_worker, cfg, s, sd, splits, steps, per, ckpt, maps): (s, sd) for s, sd in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                spec, sd = futs[f]; r = f.result(); rows.append(r)
                st = f"test_reward={r['test_reward_mean']:+.4f}" if "test_reward_mean" in r else r.get("status", "?")
                print(f"  [{i}/{len(jobs)}] {spec.name:<38} seed={sd} {st}")

    summary = write_result_set(cfg, rows, out)
    if summary is None:
        print("every run failed"); return 1
    if plots_on:
        from evaluation.mapplots import plot_all
        plot_all(out)          # never raises; a missing matplotlib prints one line

    print("\n" + "=" * 140)
    print(f"{'model':<40}" + "".join(f"{h[1]:>11}" for h in HEADLINE))
    print("-" * 140)

    for row in sorted(summary, key=lambda r: -float(r.get("test_reward_mean_mean", 0))):
        tag = "*" if row.get("proposed") else " "
        print(f"{tag}{row['model']:<39}" + "".join(f"{row.get(k+'_mean', 0.0):>11.4f}" for k, _, _ in HEADLINE))
    print("=" * 140)
    sizes = [int(x) for x in (getattr(cfg.data, "transfer_node_sizes", None) or [])]
    if sizes and any(f"tx{sizes[0]}_reward_mean_mean" in r for r in summary):
        trained = ", ".join(str(int(x)) for x in cfg.data.node_sizes)
        print(f"\nSCALABILITY — trained on {trained} nodes, evaluated on held-out sizes")
        head = "".join(f"{'tx'+str(s)+' rwd':>13}{'delta':>9}" for s in sizes)
        print(f"{'model':<40}{'test rwd':>11}" + head)
        print("-" * (51 + 22 * len(sizes)))
        for row in sorted(summary, key=lambda r: -float(r.get("test_reward_mean_mean", 0))):
            base = float(row.get("test_reward_mean_mean", 0.0))
            cells = ""
            for s in sizes:
                v = row.get(f"tx{s}_reward_mean_mean")
                cells += f"{v:>13.4f}{v - base:>+9.4f}" if v is not None else f"{'--':>13}{'--':>9}"
            tag = "*" if row.get("proposed") else " "
            print(f"{tag}{row['model']:<39}{base:>11.4f}" + cells)

    print(f"\n{(time.time()-t0)/60:.1f} min -> {out}/")
    if plots_on:
        print(f"maps and figures -> {out}/maps/  {out}/figures/  (map data: {out}/map_data/)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
