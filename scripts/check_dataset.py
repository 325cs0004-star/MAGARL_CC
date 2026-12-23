#!/usr/bin/env python3
"""Stage 2 of the pipeline: validate the dataset before spending compute on it.

    python scripts/check_dataset.py

Three questions, each of which invalidates everything downstream if answered
wrong:

  1. Does the benchmark discriminate? Enough feasible hosts per decision, and a
     rule-based allocator clearly ahead of random. If NodeRanking cannot be told
     apart from Random, no claim about a learned model is supportable.
  2. Is any reward term saturated? A term sitting at its ceiling for most
     candidates carries no gradient and cannot rank hosts, however sensible it
     looks on paper.
  3. Does every reported signal actually vary? A metric pinned at a bound for
     every policy is not a weak result, it is a non-result: it will fill a
     column in the paper while being incapable of separating any two models.
     This catches the failure mode where a constraint is enforced upstream --
     the feasibility mask already guarantees the delay budget, so an SLA
     violation can never occur and its metric is identically zero.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config import load_config, parse_override, set_by_path            # noqa: E402
from data.episodes import load_manifest, load_split                    # noqa: E402
from env.iot_env import EpisodeIoTEnv                                  # noqa: E402
from baselines.heuristics import (AdmissionNodeRankingAllocator, GreedyAllocator,  # noqa: E402
                                  MobilityAwareAllocator, NodeRankingAllocator,
                                  RandomAllocator)

TERMS = [("mobility_stability", 0.90), ("backup_redundancy", 0.90), ("topology_adapt", 0.90)]

# Per-step signals that reach the results table, either as a metric themselves or
# as the quantity a reported metric averages. Keep in step with METRICS in
# scripts/run_experiment.py.
GUARDED = ("accepted", "invalid_action", "sla_violation", "mobility_stability",
           "backup_redundancy", "topology_adapt", "recovery_allocation", "handoff_success",
           "revenue_to_cost", "path_hops", "delay", "path_latency",
           "wireless_sla_violation", "end_to_end_packet_loss",
           "cpu_utilization", "storage_utilization", "link_bandwidth_demand",
           "load_balance_jain")
# Signals only defined where a placement happened. This set must match the
# accepted-only reductions in evaluation/runner.evaluate exactly, or the guard
# tests a different quantity from the one the results table reports and can pass
# a metric the table shows as flat. `delay` and `path_latency` are deliberately
# NOT here: runner averages them over all steps.
ACCEPTED_ONLY = {"mobility_stability", "backup_redundancy", "topology_adapt",
                 "revenue_to_cost", "path_hops", "end_to_end_packet_loss"}
BOUND_EPS = 1e-9      # a structural constant sits *exactly* on its bound
FLAT_REL = 0.02       # below this relative spread, a metric ranks nothing useful


def rollout(cfg, eps, policy, seed, n_ep):
    env = EpisodeIoTEnv(cfg, eps, seed=seed)
    rng = np.random.default_rng(seed)
    rew, steps, acc, choices, outages = 0.0, 0, {k: [] for k, _ in TERMS}, [], []
    series, flags = {}, []
    for i in range(n_ep):
        obs = env.reset(episode_index=i); done = False
        while not done:
            m = obs["action_mask"]; choices.append(float(m[:-1].sum()))
            a = policy(obs, rng=rng) if isinstance(policy, RandomAllocator) else policy(obs)
            obs, r, done, info = env.step(a); rew += r; steps += 1
            flags.append(float(info["accepted"]))
            for k, v in info.items():
                if isinstance(v, (int, float)):
                    series.setdefault(k, []).append(float(v))
            if info["accepted"]:
                for k, _ in TERMS: acc[k].append(info[k])
            if info["handoff_success"]: outages.append(info["restore_steps"])
    return rew / max(1, steps), float(np.mean(choices)), acc, outages, series, flags


def reported(series, flags):
    """Reduce one policy's per-step signals exactly as the results table does.

    Kept deliberately in step with evaluation/runner.evaluate: acceptance is
    normalised over arrivals rather than steps (idle steps carry no request),
    handoff success is a rate over handoff requests, and only the placement-
    quality signals are averaged over accepted steps.
    """
    f = np.asarray(flags, dtype=float) > 0.5
    idle = np.asarray(series.get("idle_step", [0.0]), dtype=float)
    busy = idle < 0.5
    arrivals = max(1.0, float(busy.sum()))
    out = {}
    for k in GUARDED:
        v = np.asarray(series.get(k, []), dtype=float)
        if not v.size:
            continue
        if k == "accepted":
            out[k] = float(v.sum()) / arrivals
        elif k == "handoff_success":
            req = float(np.asarray(series.get("is_handoff", [0.0]), dtype=float).sum())
            out[k] = float(v.sum()) / max(1.0, req)
        elif k in ACCEPTED_ONLY and f.any():
            out[k] = float(v[f].mean())
        else:
            out[k] = float(v.mean())
    got = float(np.asarray(series.get("accepted", [0.0]), dtype=float).sum())
    could = float(np.asarray(series.get("feasible_upper_bound", [0.0]), dtype=float).sum())
    if could > 0:
        out["feasible_normalized_acceptance"] = min(got / could, 1.0)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val")
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    cfg = load_config()
    for it in a.set:
        k, v = parse_override(it); set_by_path(cfg, k, v)

    eps = load_split(cfg.data.dir, a.split)
    man = load_manifest(cfg.data.dir)
    n = min(a.episodes, len(eps))
    print(f"\ndataset={cfg.data.dir}  split={a.split}  {len(eps)} episodes "
          f"(checking {n})  link_model={cfg.topology.link_model}")
    if man:
        print(f"  families={man.get('families')}  sizes={man.get('node_sizes')}")

    # An admission-capable policy has to be in here, or the guard cannot tell a
    # metric that is structurally pinned from one that is merely pinned for
    # policies incapable of expressing the decision it measures.
    pols = [("Random", RandomAllocator()), ("Greedy", GreedyAllocator()),
            ("NodeRanking", NodeRankingAllocator()), ("MobilityAware", MobilityAwareAllocator()),
            ("NR+Admission", AdmissionNodeRankingAllocator())]
    res = {nm: rollout(cfg, eps, pl, 3, n) for nm, pl in pols}
    ok = True

    print(f"\n{'policy':<16}{'reward':>10}{'choices':>10}")
    for nm, _ in pols:
        print(f"{nm:<16}{res[nm][0]:>10.4f}{res[nm][1]:>10.2f}")

    if str(getattr(cfg.topology, "radio_model", "legacy")) == "log_distance":
        radio = res["NodeRanking"][4]
        mean = lambda key: float(np.mean(radio.get(key, [0.0])))  # noqa: E731
        print("\n--- physical channel operating point ---")
        print(f"  mean selected-link path loss    {mean('mean_link_path_loss_db'):>7.2f} dB")
        print(f"  mean selected-link SNR          {mean('mean_link_snr_db'):>7.2f} dB")
        print(f"  radio candidate outage rate     {mean('radio_outage_rate'):>7.3f}")
        print(f"  accepted end-to-end loss        {reported(radio, res['NodeRanking'][5]).get('end_to_end_packet_loss', 0.0):>7.3f}")

    print("\n--- 1. does the benchmark discriminate? ---")
    ch = res["NodeRanking"][1]; ok &= ch >= 4.0
    print(f"  feasible choices per decision   {ch:>7.2f}   need >= 4    [{'PASS' if ch>=4 else 'FAIL'}]")
    nr, rd = res["NodeRanking"][0], res["Random"][0]
    marg = (nr - rd) / max(abs(rd), 1e-9) * 100; ok &= marg >= 10
    print(f"  NodeRanking over Random         {marg:>6.1f}%   need >= 10%  [{'PASS' if marg>=10 else 'FAIL'}]")

    print("\n--- 2. is any reward term saturated? ---")
    ref = res["NodeRanking"][2]
    for k, cap in TERMS:
        v = np.asarray(ref[k], dtype=float)
        if not v.size:
            print(f"  {k:<22} no samples                     [SKIP]"); continue
        ceil = float(np.mean(v >= 0.999)); ok &= ceil < cap
        print(f"  {k:<22} at-ceiling {ceil:>5.3f}  mean {v.mean():>5.3f} [{'PASS' if ceil<cap else 'FAIL'}]")
    out = np.asarray(res["NodeRanking"][3], dtype=float)
    if out.size:
        d = np.unique(out).size
        print(f"  restore outage         {d} distinct values, mean {out.mean():>5.2f} "
              f"[{'PASS' if d>=3 else 'THIN'}]")

    print("\n--- 3. does every reported signal actually vary? ---")
    known = set(getattr(getattr(cfg, "validation", None), "known_pinned", None) or [])
    table = {nm: reported(res[nm][4], res[nm][5]) for nm, _ in pols}
    names = sorted({k for d in table.values() for k in d})
    flagged, acked = [], []
    for k in names:
        vals = np.array([table[nm][k] for nm, _ in pols if k in table[nm]], dtype=float)
        if vals.size < 2:
            continue
        at_zero = int(np.sum(np.abs(vals) < BOUND_EPS))
        at_one = int(np.sum(np.abs(vals - 1.0) < BOUND_EPS))
        spread = float(vals.max() - vals.min())
        rel = spread / max(abs(float(vals.mean())), 1e-9)
        # Pinned for every policy but at most one: whatever the remaining policy
        # scores, the metric cannot order the models the paper is about.
        pinned, bound = max((at_zero, 0.0), (at_one, 1.0))
        if pinned >= vals.size - 1 and pinned >= 2:
            note = f"pinned at {bound:.0f} for {pinned}/{vals.size} policies"
            if k in known:
                verdict, note = "ACK", note + ", acknowledged"
                acked.append(k)
            else:
                verdict = "FAIL"
                flagged.append(k)
                ok = False
        elif rel < FLAT_REL:
            verdict, note = "WARN", f"{rel * 100:.1f}% spread across policies"
        else:
            verdict, note = "PASS", f"{vals.min():.3f}-{vals.max():.3f}"
        print(f"  {k:<34} {note:<38} [{verdict}]")

    if flagged or acked:
        print("\n  A pinned signal is enforced somewhere upstream of the policy -- check the")
        print("  feasibility mask before the reward. Either make the decision reachable, or")
        print("  drop the metric; do not report a column that cannot separate two models.")
    if acked:
        print(f"  acknowledged in validation.known_pinned (still unfixed): {', '.join(acked)}")
    if flagged:
        print(f"  unacknowledged: {', '.join(flagged)}")

    print(f"\n{'READY TO RUN' if ok else 'DO NOT RUN — fix the FAIL lines first'}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
