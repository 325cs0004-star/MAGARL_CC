"""Replay of saved checkpoints .

Loads each saved (policy, seed) and re-runs only the evaluation (main view, provisions view, held-out
sizes) on the stored episodes, under the current configuration. Which keys a replay may change is
fixed in evaluation/checkpoints.py (EVAL_ONLY_KEYS); a change to any other key is refused before any
evaluation starts. The replay shares `score_policy` and `result_row` with the training run, so the
row it writes has the same columns and, with the switches unchanged, the same values.

Each finished job is written to <out>/replay_jobs/<slug>__seed<N>.json with a key made of the
checkpoint and the evaluation settings. A second call with the same inputs reuses those files and
evaluates nothing (idempotent); a call with other evaluation switches recomputes only what changed.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from config import resolve_device
from evaluation.checkpoints import (CheckpointError, EVAL_ONLY_KEYS, check_dataset, check_replayable,
                                    checkpoint_paths, find_sidecars, load_checkpoint, training_view)
from evaluation.registry import all_specs
from evaluation.runner import (agent_policy, make_agent, make_env, result_row, rule_policy,
                               score_policy)
from evaluation.mapplots import plot_all
from models.spec import ModelSpec

# Keys outside the training view that do not change what an evaluation computes.
_BOOKKEEPING = ("experiment.seeds", "experiment.policy_set", "experiment.out_dir",
                "experiment.save_checkpoints", "experiment.checkpoint_dir", "experiment.map_plots",
                "experiment.torch_threads", "device", "data.dir", "validation.known_pinned")


def map_plots_on(cfg) -> bool:
    """experiment.map_plots (v4, default true): record map data during evaluation and draw the maps
    and result figures after the result files. Evaluation-only: it changes no number."""
    return bool(getattr(cfg.experiment, "map_plots", True))


def _spec_for(cfg, side: Dict[str, Any]) -> ModelSpec:
    """The registry's specification of the policy when the current set has it, else the saved one."""
    for s in all_specs(cfg):
        if s.name == side["policy"]:
            return s
    return ModelSpec(**side["spec"])


def replay_variant(cfg, spec: ModelSpec, seed: int, splits, side: Dict[str, Any], pt_path,
                   log=print, maps_dir=None) -> Dict[str, Any]:
    """The result row of one saved policy under the current evaluation switches."""
    device = resolve_device(str(cfg.device))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    started = time.time()
    val_env = make_env(cfg, spec, splits["val"], seed=seed + 20_000)
    test_env = make_env(cfg, spec, splits["test"], seed=seed + 30_000)
    if side["kind"] == "rule":
        fn: Callable = rule_policy(cfg, spec, seed)
    else:
        agent = make_agent(cfg, spec, device)
        load_checkpoint(pt_path, side, agent)
        fn = agent_policy(agent)
    rec = None
    if maps_dir is not None:
        try:
            from evaluation.mapplots import make_recorder
            rec = make_recorder(cfg, spec, seed, splits, maps_dir)
        except Exception as exc:                       # noqa: BLE001
            print(f"  map recording off for {spec.name} seed {seed}: {type(exc).__name__}: {exc}")
    val, test, curve, transfer, provisions = score_policy(cfg, spec, seed, splits, fn, val_env, test_env,
                                                          observer=rec)
    row = result_row(cfg, spec, seed, int(side["train_steps"]), started,
                     val, test, curve, transfer, provisions)
    log(f"  {spec.name:<38} seed={seed} replay test_reward={test['reward_mean']:+.4f} "
        f"val_reward={val['reward_mean']:+.4f} ({row['wall_seconds']:.0f}s)")
    return row


def _job_key(cfg, side: Dict[str, Any]) -> str:
    tree = json.loads(json.dumps(dict(cfg), default=str))
    from evaluation.checkpoints import _drop
    for k in _BOOKKEEPING:
        _drop(tree, k)
    blob = json.dumps({"cfg": tree, "ckpt": side.get("checkpoint_sha256"),
                       "cfg_train": side["config_sha256"], "steps": side["train_steps"]},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def changed_eval_keys(cfg, side: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    """Evaluation-only keys whose value now differs from the one saved: {key: (saved, now)},
    leaving out the bookkeeping ones."""
    from evaluation.checkpoints import _flatten
    now = _flatten(json.loads(json.dumps(dict(cfg), default=str)))
    out = {}
    for k, v in (side.get("eval_config") or {}).items():
        if k in _BOOKKEEPING:
            continue
        if now.get(k) != v:
            out[k] = (v, now.get(k))
    return out


def plan_replay(cfg, ckpt_dirs: Sequence, seeds: Optional[Sequence[int]] = None,
                models: Optional[Sequence[str]] = None, ignore_dataset: bool = False
                ) -> List[Tuple[ModelSpec, int, Path, Dict[str, Any]]]:
    """Find and validate every job before anything is evaluated. Raises CheckpointError listing
    every refusal (not only the first)."""
    found = find_sidecars(*ckpt_dirs)
    if not found:
        raise CheckpointError("no checkpoint sidecars found in " + ", ".join(str(d) for d in ckpt_dirs))
    order = {s.name: i for i, s in enumerate(all_specs(cfg))}
    keys = sorted(found, key=lambda k: (k[1], order.get(k[0], len(order)), k[0]))
    if seeds is not None:
        keys = [k for k in keys if k[1] in {int(x) for x in seeds}]
    if models:
        keys = [k for k in keys if any(fnmatch.fnmatch(k[0], p) for p in models)]
    if not keys:
        raise CheckpointError("no checkpoint matches the --seeds / --models filter")
    plan, problems = [], []
    for key in keys:
        js, side = found[key]
        spec = _spec_for(cfg, side)
        try:
            check_replayable(cfg, side, spec)
            if not ignore_dataset:
                bad = check_dataset(cfg, side)
                if bad:
                    raise CheckpointError(f"{side['policy']} seed {side['seed']}: the stored "
                                          f"{', '.join(bad)} episodes differ from the ones it was trained on")
            pt, _ = checkpoint_paths(js.parent, side["policy"], side["seed"])
            if side["kind"] == "learned" and not pt.is_file():
                raise CheckpointError(f"{side['policy']} seed {side['seed']}: {pt.name} is missing")
            plan.append((spec, int(side["seed"]), pt, side))
        except CheckpointError as exc:
            problems.append(str(exc))
    if problems:
        shown = problems[:10]
        raise CheckpointError(f"replay refused ({len(problems)} of {len(keys)} checkpoints):\n  "
                              + "\n  ".join(shown) + ("\n  ..." if len(problems) > 10 else ""))
    return plan


def run_replay(cfg, ckpt_dirs: Sequence, out_dir, splits: Dict[str, list], seeds=None, models=None,
               ignore_dataset: bool = False, log=print) -> Optional[List[Dict[str, Any]]]:
    """Replay every planned job, write the result set, return the summary rows (None if all failed)."""
    from scripts.run_experiment import write_result_set      # same writer as a training run
    plan = plan_replay(cfg, ckpt_dirs, seeds, models, ignore_dataset)
    out = Path(out_dir)
    jobs_dir = out / "replay_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = (out / "map_data") if map_plots_on(cfg) else None
    rows: List[Dict[str, Any]] = []
    for i, (spec, seed, pt, side) in enumerate(plan, 1):
        job = jobs_dir / pt.with_suffix(".json").name
        key = _job_key(cfg, side)
        row = None
        if job.is_file():
            try:
                saved = json.loads(job.read_text())
                if saved.get("key") == key:
                    row = saved["row"]; row["_timeseries"] = saved["timeseries"]
                    log(f"  [{i}/{len(plan)}] {spec.name:<38} seed={seed} reused")
            except (OSError, ValueError, KeyError):
                row = None
        if row is None:
            try:
                row = replay_variant(cfg, spec, seed, splits, side, pt, log=log, maps_dir=maps_dir)
                tmp = job.with_name(job.name + f".tmp{os.getpid()}")
                tmp.write_text(json.dumps({"key": key, "row": {k: v for k, v in row.items() if k != "_timeseries"},
                                           "timeseries": row["_timeseries"],
                                           "checkpoint_sha256": side.get("checkpoint_sha256")}))
                os.replace(tmp, job)
            except Exception as exc:                       # as in a training run: the row records it
                print(f"  {spec.name:<38} seed={seed} FAILED: {type(exc).__name__}: {exc}")
                row = {"model": spec.name, "family": spec.family, "seed": seed,
                       "status": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
    summary = write_result_set(cfg, rows, out)
    if summary is not None and map_plots_on(cfg):
        plot_all(out)                    # v4: maps and figures with the results, never fails the replay
    return summary
