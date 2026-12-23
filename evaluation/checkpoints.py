"""Checkpoints of trained policies .

After the training of each (policy, seed) and before any evaluation, the run writes

    <checkpoint dir>/<policy_slug>__seed<N>.pt      the learned state (learned policies only)
    <checkpoint dir>/<policy_slug>__seed<N>.json    the sidecar: what the file is and how it was made

so that scripts/replay_checkpoints.py can evaluate the policy again, under changed evaluation-only
switches, without retraining. Saving reads state and draws no random number, so it cannot change a
training or an evaluation result.

The sidecar fixes what a replay may change. `EVAL_ONLY_KEYS` lists the configuration keys that act
only when a trained policy is scored; every other key of the resolved configuration defines the
training (or the world it was trained in) and is hashed into `config_sha256`. A replay under a
different hash is refused.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

BUILD_NAME = "MAGARL_IoT_Edge_Resource_Allocation"
FORMAT = "magarl-checkpoint"
FORMAT_VERSION = 1

# Configuration keys that act only at evaluation time (or are bookkeeping of the run). A replay may
# change exactly these. Everything else is a training key: changing it means the stored weights were
# not produced by the configuration being replayed.
#   env.fix_handoff_lifecycle      how a handoff is offered and a failed task detached; scoring only
#                                  when the policy is replayed (the corrected replay)
#   experiment.val_episodes,
#   experiment.test_episodes,
#   data.val_episodes, data.test_episodes
#                                  how many stored episodes are scored; the stored data are checked
#                                  by the manifest hashes
#   experiment.timeseries_bins     points of the long-term curve
#   data.transfer_node_sizes       which held-out sizes are scored
#   own_config.provisions_view     whether the second view is scored
#   data.dir                       where the stored episodes are read (hashes are checked instead)
#   device, experiment.torch_threads
#                                  where the evaluation runs
#   experiment.seeds, .policy_set, .out_dir, .save_checkpoints, .checkpoint_dir, .map_plots
#                                  which jobs and where the files go
#   validation.known_pinned        the gate's acknowledgement list
EVAL_ONLY_KEYS: Tuple[str, ...] = (
    "env.fix_handoff_lifecycle",
    "experiment.val_episodes", "experiment.test_episodes", "experiment.timeseries_bins",
    "data.val_episodes", "data.test_episodes", "data.transfer_node_sizes", "data.dir",
    "own_config.provisions_view",
    "device", "experiment.torch_threads",
    "experiment.seeds", "experiment.policy_set", "experiment.out_dir",
    "experiment.save_checkpoints", "experiment.checkpoint_dir", "experiment.map_plots",
    "validation.known_pinned",
)


class CheckpointError(RuntimeError):
    """A checkpoint is missing, damaged, or does not belong to the configuration being replayed."""


# ------------------------------------------------------------------ names
def policy_slug(name: str) -> str:
    """Non-alphanumeric runs become one underscore."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def checkpoint_paths(ckpt_dir, name: str, seed: int) -> Tuple[Path, Path]:
    stem = f"{policy_slug(name)}__seed{int(seed)}"
    d = Path(ckpt_dir)
    return d / f"{stem}.pt", d / f"{stem}.json"


def resolve_checkpoint_dir(cfg, out_dir, root=None) -> Optional[Path]:
    """None when saving is off. `experiment.checkpoint_dir` is `<results>/checkpoints` by default:
    the `checkpoints` folder inside the run's results folder. Any other relative value is taken
    from `root` (the build folder) like `experiment.out_dir`."""
    ex = cfg.experiment
    if not bool(getattr(ex, "save_checkpoints", False)):
        return None
    raw = str(getattr(ex, "checkpoint_dir", "<results>/checkpoints"))
    if raw.startswith("<results>"):
        return Path(out_dir) / raw[len("<results>"):].strip("/\\")
    p = Path(raw)
    return p if p.is_absolute() or root is None else Path(root) / p


# ----------------------------------------------------------------- config
def _drop(tree: Dict[str, Any], dotted: str) -> None:
    parts = dotted.split(".")
    node = tree
    for p in parts[:-1]:
        node = node.get(p)
        if not isinstance(node, dict):
            return
    node.pop(parts[-1], None)


def training_view(cfg) -> Dict[str, Any]:
    """The resolved configuration without the evaluation-only keys: what defines the training."""
    tree = copy.deepcopy(json.loads(json.dumps(dict(cfg), default=str)))
    for key in EVAL_ONLY_KEYS:
        _drop(tree, key)
    return tree


def eval_view(cfg) -> Dict[str, Any]:
    """The values the evaluation-only keys had (kept in the sidecar to show what a replay changed)."""
    tree = json.loads(json.dumps(dict(cfg), default=str))
    flat = _flatten(tree)
    return {k: flat[k] for k in EVAL_ONLY_KEYS if k in flat}


def config_sha256(view: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(view, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _flatten(tree: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(tree, dict):
        out: Dict[str, Any] = {}
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}{k}."))
        return out
    return {prefix[:-1]: tree}


def differing_keys(saved: Dict[str, Any], current: Dict[str, Any]) -> List[str]:
    a, b = _flatten(saved), _flatten(current)
    return sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))


def dataset_hashes(cfg) -> Dict[str, str]:
    """Per-split hashes from the dataset's manifest.json (written by build_dataset); {} if absent."""
    p = Path(str(cfg.data.dir)) / "manifest.json"
    try:
        m = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return {k: v.get("sha256_16", "") for k, v in m.get("splits", {}).items()}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


# ------------------------------------------------------------------- save
def save_checkpoint(ckpt_dir, cfg, spec, seed: int, agent, train_steps: int) -> Dict[str, Any]:
    """Write the .pt (learned policies) and the sidecar. Returns the sidecar.

    A rule-based policy (`agent is None`) has no weights: only the sidecar is written, with
    kind "rule". Called after training and before the first evaluation.
    """
    pt, js = checkpoint_paths(ckpt_dir, spec.name, seed)
    view = training_view(cfg)
    side: Dict[str, Any] = {
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "kind": "rule" if agent is None else "learned",
        "policy": spec.name, "policy_slug": policy_slug(spec.name), "seed": int(seed),
        "train_steps": int(train_steps),
        "spec": dataclasses.asdict(spec),
        # the fields that decide what the policy sees, what it learned from and what is re-offered
        "obs_profile": spec.obs_profile, "reward_mode": spec.reward_mode, "relief": spec.relief,
        "own_config": bool(spec.own_config),
        "training_config": view, "config_sha256": config_sha256(view),
        "eval_only_keys": list(EVAL_ONLY_KEYS), "eval_config": eval_view(cfg),
        "dataset_sha256_16": dataset_hashes(cfg),
        "build": BUILD_NAME, "torch_version": torch.__version__,
        "device": str(getattr(agent, "device", "cpu")),
    }
    if agent is not None:
        payload = {"format": FORMAT, "format_version": FORMAT_VERSION, "policy": spec.name,
                   "seed": int(seed), "algo": spec.algo, "config_sha256": side["config_sha256"],
                   "state": agent.checkpoint_state()}
        tmp = pt.with_name(pt.name + f".tmp{os.getpid()}")
        pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, tmp)
        os.replace(tmp, pt)
        side["checkpoint_file"] = pt.name
        side["checkpoint_sha256"] = sha256_file(pt)
        side["checkpoint_bytes"] = pt.stat().st_size
        side["tensors"] = {k: int(sum(t.numel() for t in v.values())) if isinstance(v, dict) else 1
                           for k, v in payload["state"].items()}
    else:
        side["checkpoint_file"] = None
        side["checkpoint_sha256"] = None
        side["checkpoint_bytes"] = 0
    # the save time is informative only: it is outside the config hash and the checkpoint hash
    side["saved_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _atomic_write_bytes(js, (json.dumps(side, indent=2, sort_keys=True) + "\n").encode())
    return side


# ------------------------------------------------------------------- load
def read_sidecar(path) -> Dict[str, Any]:
    try:
        side = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"{path}: cannot read sidecar ({exc})")
    if side.get("format") != FORMAT:
        raise CheckpointError(f"{path}: not a {FORMAT} sidecar")
    return side


def find_sidecars(*dirs) -> Dict[Tuple[str, int], Tuple[Path, Dict[str, Any]]]:
    """All sidecars under the given folders, keyed by (policy, seed). The same pair in two folders
    stops the replay, as in the seed-batch merge."""
    found: Dict[Tuple[str, int], Tuple[Path, Dict[str, Any]]] = {}
    for d in dirs:
        for js in sorted(Path(d).glob("*__seed*.json")):
            side = read_sidecar(js)
            key = (side["policy"], int(side["seed"]))
            if key in found:
                raise CheckpointError(f"{key} is in both {found[key][0].parent} and {js.parent}")
            found[key] = (js, side)
    return found


def check_replayable(cfg, side: Dict[str, Any], spec) -> None:
    """Refuse a replay whose training-defining configuration, policy specification or stored
    dataset differs from the one the checkpoint was made under."""
    name = f"{side.get('policy')} seed {side.get('seed')}"
    if dataclasses.asdict(spec) != side["spec"]:
        raise CheckpointError(f"{name}: the policy specification differs from the saved one")
    cur = training_view(cfg)
    if config_sha256(cur) != side["config_sha256"]:
        keys = differing_keys(side["training_config"], cur)
        raise CheckpointError(
            f"{name}: training-defining configuration differs from the saved one: "
            + ", ".join(keys[:12]) + (" ..." if len(keys) > 12 else "")
            + ". A replay may change only the evaluation-only keys (evaluation/checkpoints.py EVAL_ONLY_KEYS).")


def check_dataset(cfg, side: Dict[str, Any]) -> List[str]:
    """Splits whose hash differs from the one saved ([] when equal or when either side has none)."""
    saved, now = side.get("dataset_sha256_16") or {}, dataset_hashes(cfg)
    return sorted(k for k in saved if k in now and saved[k] != now[k])


def load_checkpoint(path, side: Dict[str, Any], agent) -> None:
    """Load the learned state into `agent`, after checking the file against its sidecar."""
    p = Path(path)
    if not p.is_file():
        raise CheckpointError(f"{p}: checkpoint file missing")
    digest = sha256_file(p)
    if digest != side.get("checkpoint_sha256"):
        raise CheckpointError(f"{p.name}: sha256 differs from the sidecar (file damaged or replaced)")
    ck = torch.load(p, map_location=getattr(agent, "device", "cpu"), weights_only=True)
    if ck.get("format") != FORMAT or ck.get("config_sha256") != side["config_sha256"]:
        raise CheckpointError(f"{p.name}: payload does not match its sidecar")
    agent.load_checkpoint_state(ck["state"])
