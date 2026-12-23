"""Minimal nested-config loader.

Deliberately avoids Hydra, which rewrites the working directory on every run and
scatters `outputs/<date>/<time>/` trees, making result files hard to trace back
to a command.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

import yaml

CONFIG_PATH = Path(__file__).parent / "configs" / "default.yaml"


class Cfg(dict):
    """dict with attribute access, nested."""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc
        return Cfg(v) if isinstance(v, dict) else v

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def deepcopy(self) -> "Cfg":
        return Cfg(copy.deepcopy(dict(self)))


def load_config(path: str | Path | None = None, overrides: Dict[str, Any] | None = None) -> Cfg:
    path = Path(path) if path else CONFIG_PATH
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    cfg = Cfg(raw)
    for key, value in (overrides or {}).items():
        set_by_path(cfg, key, value)
    return cfg


def set_by_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """`set_by_path(cfg, "ppo.lr", 1e-4)`."""
    parts = dotted.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    """Parse `a.b=1.5` from the command line into ("a.b", 1.5)."""
    if "=" not in text:
        raise ValueError(f"override must look like key=value, got {text!r}")
    key, _, raw = text.partition("=")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError:
        value = raw
    return key.strip(), value


def resolve_device(requested: str = "auto") -> "object":
    """Turn a config value into a real torch device.

    "auto" picks CUDA when present, otherwise CPU.  An explicit request is
    honoured but falls back with a warning rather than crashing -- a run that
    dies three hours in because a machine has no GPU is worse than a slow one.

    Apple MPS is deliberately *not* chosen by auto.  Measured on this workload
    (60 nodes, batch 48): the DSAC update is 1.45x faster on MPS, but `act()`
    runs at batch size 1 every environment step and goes 2.0 -> 25.5 ms from
    transfer overhead, making the end-to-end train step 0.91x -- slower than
    CPU.  Request `--device mps` explicitly if your own benchmark disagrees.
    """
    import torch

    want = str(requested).strip().lower()
    if want in ("auto", ""):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if want.startswith("cuda") and not torch.cuda.is_available():
        print(f"[device] {requested!r} requested but CUDA is unavailable -- falling back to CPU")
        return torch.device("cpu")
    if want == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        print("[device] 'mps' requested but unavailable -- falling back to CPU")
        return torch.device("cpu")
    return torch.device(want)


def describe_device(device) -> str:
    import torch

    if device.type == "cuda":
        i = device.index or 0
        name = torch.cuda.get_device_name(i)
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        return f"cuda:{i} ({name}, {total:.1f} GB, torch {torch.__version__}+cu{torch.version.cuda})"
    if device.type == "mps":
        return f"mps (Apple GPU, torch {torch.__version__})"
    return f"cpu ({torch.get_num_threads()} threads, torch {torch.__version__})"
