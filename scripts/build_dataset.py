#!/usr/bin/env python3
"""Stage 1 of the pipeline: generate the episode dataset.

    python scripts/build_dataset.py
    python scripts/build_dataset.py --set data.train_episodes=400 topology.link_model=waxman

Writes train/val/test splits plus a manifest recording the generator parameters
and a content hash, so a result can be traced to the data that produced it.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import load_config, parse_override, set_by_path       # noqa: E402
from data.episodes import build_dataset, load_split               # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    cfg = load_config()
    for it in a.set:
        k, v = parse_override(it); set_by_path(cfg, k, v)
    out = Path(a.out or cfg.data.dir)
    if not out.is_absolute():
        out = ROOT / out
    seed = int(a.seed if a.seed is not None else cfg.seed)

    print(f"building dataset -> {out}   (seed {seed}, link_model={cfg.topology.link_model})")
    m = build_dataset(cfg, out, seed=seed)

    print("\nsanity check — splits must be disjoint and non-empty:")
    ids = {}
    for s in ("train", "val", "test"):
        eps = load_split(out, s)
        ids[s] = {(e.family, e.placement, e.num_nodes, float(e.positions.sum())) for e in eps}
        fams = {}
        for e in eps:
            fams[e.family] = fams.get(e.family, 0) + 1
        print(f"  {s:<6} {len(eps):>4} episodes  {fams}")
    overlap = (ids['train'] & ids['test']) | (ids['val'] & ids['test'])
    print(f"  train/val vs test overlap: {len(overlap)} episodes "
          f"{'OK' if not overlap else 'LEAKAGE — do not use'}")
    print(f"\nmanifest: {out/'manifest.json'}")
    return 0 if not overlap else 1


if __name__ == "__main__":
    raise SystemExit(main())
