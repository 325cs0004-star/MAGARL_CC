#!/usr/bin/env python3
"""Replay saved checkpoints: evaluate trained policies again without retraining.

A run with experiment.save_checkpoints (the default) leaves <results>/checkpoints/. This script loads
each saved (policy, seed), re-runs only the evaluation (main view, provisions view, held-out sizes) on the
stored episodes and writes per_seed_results.csv, summary.csv, significance_vs_proposed.csv and
timeseries.csv, in the format of a normal run, into a separate folder.

    .venv/bin/python scripts/replay_checkpoints.py --checkpoints results/checkpoints \\
        --out-dir results_replay_lifecycle --set env.fix_handoff_lifecycle=true

Several --checkpoints folders (seed batches run into separate result folders) are replayed together into
one result set.

Only evaluation-only keys may be changed with --set (evaluation/checkpoints.py, EVAL_ONLY_KEYS):
env.fix_handoff_lifecycle, experiment.val_episodes, experiment.test_episodes, experiment.timeseries_bins,
data.transfer_node_sizes, own_config.provisions_view, data.val_episodes, data.test_episodes, data.dir,
device, experiment.torch_threads. Any other change is refused before anything is evaluated.

The base configuration is the resolved_config.yaml that the original run wrote beside its checkpoints
folder (use --config to name another, or --default-config to start from configs/default.yaml).
Running the same command again reuses the finished jobs in <out-dir>/replay_jobs/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import Cfg, describe_device, load_config, parse_override, resolve_device, set_by_path  # noqa: E402
from evaluation.checkpoints import CheckpointError, EVAL_ONLY_KEYS                                  # noqa: E402
from evaluation.replay import changed_eval_keys, plan_replay, run_replay                            # noqa: E402
from evaluation.runner import load_all_splits                                                       # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", required=True, metavar="DIR",
                   help="checkpoint folder(s) of the original run(s)")
    p.add_argument("--out-dir", required=True, help="folder for the replay results (not the original's)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="evaluation-only overrides, e.g. env.fix_handoff_lifecycle=true")
    p.add_argument("--config", default=None, help="resolved_config.yaml to start from")
    p.add_argument("--default-config", action="store_true", help="start from configs/default.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None, help="policy names or patterns")
    p.add_argument("--device", default=None)
    p.add_argument("--ignore-dataset-check", action="store_true",
                   help="replay although the stored episodes differ from those of the original run")
    return p.parse_args()


def build_cfg(a):
    base = None
    if a.config:
        base = Path(a.config)
    elif not a.default_config:
        for d in a.checkpoints:
            cand = Path(d).resolve().parent / "resolved_config.yaml"
            if cand.is_file():
                base = cand; break
    if base is not None:
        cfg = Cfg(yaml.safe_load(open(base)))
        print(f"base configuration: {base}")
    else:
        cfg = load_config()
        print("base configuration: configs/default.yaml")
    for it in a.set:
        k, v = parse_override(it); set_by_path(cfg, k, v)
    if a.device:
        cfg["device"] = a.device
    cfg["experiment"]["out_dir"] = str(a.out_dir)
    return cfg


def main() -> int:
    a = parse_args()
    cfg = build_cfg(a)
    import torch
    device = resolve_device(str(cfg.device))
    if device.type != "cuda":
        torch.set_num_threads(max(1, int(cfg.experiment.torch_threads)))
    print(f"device: {describe_device(device)}")
    try:
        plan = plan_replay(cfg, a.checkpoints, a.seeds, a.models, a.ignore_dataset_check)
    except CheckpointError as exc:
        print(str(exc)); return 2
    print(f"{len(plan)} checkpoints to replay")
    changed = changed_eval_keys(cfg, plan[0][3])
    for k, (was, now) in sorted(changed.items()):
        print(f"  evaluation switch {k}: {was!r} -> {now!r}")
    if not changed:
        print("  evaluation switches unchanged from the original run")
    out = Path(a.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    cfg_out = dict(cfg)
    cfg_out["replay"] = {"checkpoints": [str(Path(d)) for d in a.checkpoints],
                         "overrides": list(a.set), "changed_evaluation_keys": sorted(changed)}
    with open(out / "resolved_config.yaml", "w") as fh:
        yaml.safe_dump(cfg_out, fh, sort_keys=False)
    splits = load_all_splits(cfg)
    summary = run_replay(cfg, a.checkpoints, out, splits, a.seeds, a.models, a.ignore_dataset_check)
    if summary is None:
        print("every replay failed"); return 1
    print(f"replayed {len(plan)} checkpoints -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
