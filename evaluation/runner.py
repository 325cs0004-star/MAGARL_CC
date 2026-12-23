"""Train on `train`, select on `val`, report on `test`.

The split discipline is the point of this module. A model never sees a test
episode during learning, and the number reported in the paper comes only from
the test split.
"""
from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import torch

from config import resolve_device
from data.episodes import EpisodeSpec, load_split
from env.iot_env import (
    EDGE_FEATURE_DIM,
    NODE_FEATURE_DIM,
    SERVICE_FEATURE_DIM,
    EpisodeIoTEnv,
)
from evaluation.checkpoints import save_checkpoint
from evaluation.progress import Progress
from models.dsac import DSACAgent
from models.pg import PGAgent
from models.ppo import PPOAgent
from models.spec import ModelSpec


def own_config_on(cfg, spec: ModelSpec) -> bool:
    """A baseline in its own configuration , unless own_config.enabled
    is false, which gives every row MAGARL's provisions."""
    oc = getattr(cfg, "own_config", None)
    return bool(spec.own_config) and bool(getattr(oc, "enabled", True) if oc is not None else True)


def make_env(cfg, spec: ModelSpec, episodes: Sequence[EpisodeSpec], seed: int,
             provisions: bool = False) -> EpisodeIoTEnv:
    """Every model faces the identical *world* -- the same stored episodes, mobility, arrivals
    and failure events -- and is scored on the identical metrics. A baseline in its own
    configuration runs that world without MAGARL's provisions (evicted tasks re-offered
    only by its own rule, the basic observation).
    `provisions=True` gives it the
    MAGARL provisions instead (the second evaluation view); its observation profile, which
    belongs to the policy, stays its own."""
    kw = {}
    if spec.own_config:
        # own_config.enabled false (or the provisions view): the provisions on, the policy unchanged
        kw = (dict(relief=spec.relief, obs_profile=spec.obs_profile)
              if own_config_on(cfg, spec) and not provisions
              else dict(relief="all", obs_profile=spec.obs_profile))
    if spec.prior_mode == "clpp":        # the MAGARL family and the CLPP+Admission rule
        from env.clpp_observation import CLPPObservationEnv
        return CLPPObservationEnv(cfg, episodes, seed=seed, prior_mode="node_ranking", **kw)
    return EpisodeIoTEnv(cfg, episodes, seed=seed, prior_mode=spec.prior_mode or "node_ranking", **kw)


def training_reward(spec: ModelSpec):
    """The signal a model learns from, chosen by its family.

    Everything is *evaluated* on the same metrics; this only decides what the
    optimiser chases. A published baseline optimises the objective its paper
    states -- revenue-to-cost -- so the comparison is between methods as
    published, not between our reward and a reimplementation of it.
    """
    if spec.reward_mode == "revenue_cost":
        return lambda reward, info: float(info.get("revenue_to_cost", 0.0))
    return lambda reward, info: float(reward)


def node_dim(cfg) -> int:
    """Server-feature width: 12, or 13 with the verification-only observation.v4_node_width."""
    obs = cfg.get("observation", {}) if isinstance(cfg, dict) else {}
    return NODE_FEATURE_DIM + (1 if isinstance(obs, dict) and bool(obs.get("v4_node_width", False)) else 0)


def make_agent(cfg, spec: ModelSpec, device: torch.device):
    kwargs = dict(node_dim=node_dim(cfg), service_dim=SERVICE_FEATURE_DIM,
                  edge_dim=EDGE_FEATURE_DIM, device=device)
    if spec.algo == "ppo":
        return PPOAgent(cfg, spec, **kwargs)
    if spec.algo == "dsac":
        return DSACAgent(cfg, spec, **kwargs)
    if spec.algo == "pg":
        return PGAgent(cfg, spec, **kwargs)
    raise ValueError(f"no agent for algo {spec.algo!r}")


def _heuristic_for(name: str, cfg=None, own: bool = False):
    from baselines.heuristics import HEURISTICS, PUBLISHED, CLPPAdmissionAllocator
    if own and name in PUBLISHED:       # NodeRanking and Greedy in their published form
        return PUBLISHED[name]
    if name == CLPPAdmissionAllocator.name:
        if cfg is None:
            raise ValueError("the CLPP+Admission rule needs the resolved configuration")
        return CLPPAdmissionAllocator(cfg)
    for h in HEURISTICS:
        if h.name == name:
            return h
    raise KeyError(name)


# ------------------------------------------------------------------ evaluation
# Metrics tracked along the episode, not just at the end of it. The literature
# reports these as "long-term" curves against running time, because the
# interesting behaviour is how they degrade as resources and topology change --
# a single episode mean hides that entirely.
TRAJECTORY = ("reward_mean", "acceptance_ratio", "cpu_utilization",
              "storage_utilization", "link_bandwidth_demand",
              "revenue_to_cost", "failed_fraction")


def evaluate(policy_fn, env: EpisodeIoTEnv, episodes: int, progress=None,
             bins: int = 10, observer=None) -> tuple[Dict[str, float], List[Dict[str, float]]]:
    """Evaluate over the first `episodes` of the env's split, in order.

    Deterministic ordering matters: every model is scored on exactly the same
    episodes, so the comparison is paired at the episode level as well as the
    seed level.

    Returns (episode-mean metrics, long-term trajectory). The trajectory holds
    `bins` points; each is cumulative from the start of the episode to that
    point, averaged over episodes.

    `observer` (v4, evaluation/mapplots.py): optional, observe-only. It is called after each reset, around
    each step and after each episode, reads the environment and copies arrays; it draws no random number
    and changes nothing, so the returned metrics are identical with and without it.
    """
    rows: List[Dict[str, float]] = []
    bins = max(1, int(bins))
    curves: List[Dict[str, List[float]]] = [{} for _ in range(bins)]
    # Robustness across topology structure is a claim in its own right, so keep
    # the per-placement split rather than only the pooled mean.
    by_place: Dict[str, List[Dict[str, float]]] = {}
    for ep in range(int(episodes)):
        if progress is not None:
            progress(ep, int(episodes), "evaluating")
        obs = env.reset(episode_index=ep)
        placement = str(getattr(env.ep, "placement", "unknown"))
        if observer is not None:
            observer.begin(env, ep)
        if hasattr(policy_fn, "reset_history"):
            policy_fn.reset_history()
        done = False
        step_rewards: List[float] = []
        acc: Dict[str, List[float]] = {}
        while not done:
            act = policy_fn(obs)
            if observer is not None:
                observer.pre(env)
            obs, reward, done, info = env.step(act)
            if observer is not None:
                observer.post(env, act, info)
            step_rewards.append(reward)
            for k, v in info.items():
                if isinstance(v, (int, float)):
                    acc.setdefault(k, []).append(float(v))

        # Cumulative value at the end of each bin, so the curve reads as
        # "long-term X up to this point in the episode".
        n_steps = max(1, len(step_rewards))
        accepted_flags = np.asarray(acc.get("accepted", [0.0]), dtype=float)
        rev = np.asarray(acc.get("revenue_to_cost", [0.0]), dtype=float)
        for k in range(bins):
            cut = max(1, int(round((k + 1) * n_steps / bins)))
            taken = accepted_flags[:cut]
            n_acc = max(1.0, float(taken.sum()))
            point = {
                "reward_mean": float(np.mean(step_rewards[:cut])),
                "acceptance_ratio": float(taken.mean()) if taken.size else 0.0,
                "revenue_to_cost": float((rev[:cut] * taken).sum() / n_acc),
            }
            for m in ("cpu_utilization", "storage_utilization",
                      "link_bandwidth_demand", "failed_fraction"):
                vals = acc.get(m, [])
                point[m] = float(np.mean(vals[:cut])) if vals else 0.0
            for m, v in point.items():
                curves[k].setdefault(m, []).append(v)

        accepted = float(np.sum(acc.get("accepted", [0.0])))
        feasible = float(np.sum(acc.get("feasible_upper_bound", [0.0])))
        steps = max(1, len(step_rewards))
        # Acceptance is normalised over *arrivals*, not steps. Under a diurnal
        # profile most night steps carry no request at all, and dividing by them
        # would report the demand curve as if it were a property of the policy.
        idle = np.asarray(acc.get("idle_step", [0.0]), dtype=float)
        arrivals = max(1.0, steps - float(idle.sum()))
        nightv = np.asarray(acc.get("night", [0.0]), dtype=float) > 0.5
        acceptedv = np.asarray(acc.get("accepted", [0.0]), dtype=float)
        busy = idle < 0.5
        summary = env.episode_summary()
        if observer is not None:
            observer.end(env)
        flags = acc.get("accepted", [])
        pick = lambda k: [v for v, a in zip(acc.get(k, []), flags) if a > 0.5]
        handoffs = acc.get("is_handoff", [])
        feasible_handoffs = sum(h * f for h, f in zip(handoffs, acc.get("feasible_upper_bound", [])))
        ho = acc.get("handoff_success", [])
        rs = [v for v, h in zip(acc.get("restore_steps", []), ho) if h > 0.5]
        rows.append({
            "reward_mean": float(np.mean(step_rewards)),
            "acceptance_ratio": accepted / arrivals,
            "feasible_upper_bound": feasible / steps,
            "feasible_normalized_acceptance": float(np.clip(accepted / max(feasible, 1e-8), 0, 1)),
            "invalid_action_ratio": float(np.mean(acc.get("invalid_action", [0.0]))),
            "delay_mean": float(np.mean(acc.get("delay", [0.0]))),
            "path_latency_mean": float(np.mean(acc.get("path_latency", [0.0]))),
            "sla_violation_rate": float(np.mean(acc.get("sla_violation", [0.0]))),
            "wireless_sla_violation_rate": float(np.mean(acc.get("wireless_sla_violation", [0.0]))),
            "end_to_end_packet_loss_mean": (
                float(np.mean(pick("end_to_end_packet_loss")))
                if pick("end_to_end_packet_loss") else 0.0),
            "path_success_mean": (float(np.mean(pick("path_success")))
                                  if pick("path_success") else 0.0),
            # Channel diagnostics validate the operating point. They are
            # intentionally expected to match across policies on paired episodes.
            "mean_link_path_loss_db": float(np.mean(acc.get("mean_link_path_loss_db", [0.0]))),
            "mean_link_snr_db": float(np.mean(acc.get("mean_link_snr_db", [0.0]))),
            "radio_outage_rate": float(np.mean(acc.get("radio_outage_rate", [0.0]))),
            "mobility_stability_mean": float(np.mean(pick("mobility_stability"))) if pick("mobility_stability") else 0.0,
            "backup_redundancy_mean": (float(np.mean(pick("backup_redundancy")))
                                       if pick("backup_redundancy") else 0.0),
            "topology_adapt_rate": float(np.mean(pick("topology_adapt"))) if pick("topology_adapt") else 0.0,
            "restore_steps_mean": float(np.mean(rs)) if rs else 0.0,
            "migration_hops_mean": float(np.mean(pick("migration_hops"))) if pick("migration_hops") else 0.0,
            "recovery_allocation_rate": float(np.mean(acc.get("recovery_allocation", [0.0]))),
            "handoff_success_rate": summary["handoff_success_rate"],
            "handoff_drop_rate": summary["handoff_drop_rate"],
            "handoff_request_count": summary["handoff_request_count"],
            "handoff_offered_count": float(sum(handoffs)),
            "handoff_feasible_count": float(feasible_handoffs),
            "handoff_reallocated_count": float(sum(ho)),
            "served_ratio": summary["served_ratio"],
            "served_after_admission": summary["served_after_admission"],
            "new_arrival_count": summary["new_arrival_count"],
            "new_admitted_count": summary["new_admitted_count"],
            "served_count": summary["served_count"],
            "dropped_after_admission_count": summary["dropped_after_admission_count"],
            "expired_after_admission_count": summary["expired_after_admission_count"],
            "ongoing_at_end_count": summary["ongoing_at_end_count"],
            "displaced_arrival_count": summary["displaced_arrival_count"],
            # own configuration (17 Nov 2026): evicted tasks lost because relief is off; 0 otherwise
            "auto_dropped_count": summary["auto_dropped_count"],
            "cpu_utilization": float(np.mean(acc.get("cpu_utilization", [0.0]))),
            "storage_utilization": float(np.mean(acc.get("storage_utilization", [0.0]))),
            "link_bandwidth_demand": float(np.mean(acc.get("link_bandwidth_demand", [0.0]))),
            "failed_fraction": float(np.mean(acc.get("failed_fraction", [0.0]))),
            "revenue_to_cost_mean": float(np.mean(pick("revenue_to_cost"))) if pick("revenue_to_cost") else 0.0,
            "path_hops_mean": float(np.mean(pick("path_hops"))) if pick("path_hops") else 0.0,
            "load_balance_jain": float(np.mean(acc.get("load_balance_jain", [0.0]))),
            "link_churn_mean": float(np.mean(acc.get("link_churn", [0.0]))),
            # -- daily load (diurnal arrivals) --------------------------------
            "arrival_ratio": float(busy.mean()),
            "night_acceptance_ratio": float(acceptedv[nightv & busy].mean())
                                      if (nightv & busy).any() else 0.0,
            "day_acceptance_ratio": float(acceptedv[(~nightv) & busy].mean())
                                    if ((~nightv) & busy).any() else 0.0,
        })
        by_place.setdefault(placement, []).append(rows[-1])
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    for fam, group in sorted(by_place.items()):
        for m in ("reward_mean", "acceptance_ratio", "served_ratio", "mobility_stability_mean",
                  "revenue_to_cost_mean"):
            summary[f"place_{fam}_{m}"] = float(np.mean([g[m] for g in group]))
    trajectory = [
        {"bin": k + 1, "episode_fraction": round((k + 1) / bins, 4),
         **{m: float(np.mean(v)) for m, v in curves[k].items()}}
        for k in range(bins) if curves[k]
    ]
    return summary, trajectory


# --------------------------------------------------------------------- driver
def score_policy(cfg, spec: ModelSpec, seed: int, splits: Dict[str, List[EpisodeSpec]], fn: Callable,
                 val_env, test_env, bar=None, observer=None):
    """Every evaluation of one policy: validation, test, the held-out sizes and the provisions view.
    Shared by the training run and by the replay of a checkpoint (evaluation/replay.py), so the two
    cannot differ in what they score. Returns (val, test, curve, transfer, provisions)."""
    n_val = int(cfg.experiment.val_episodes)
    n_test = int(cfg.experiment.test_episodes)
    bins = int(getattr(cfg.experiment, "timeseries_bins", 10))
    cb = (lambda phase: bar.as_callback(phase)) if bar is not None else (lambda phase: None)
    val, _ = evaluate(fn, val_env, n_val, progress=cb("validating"), bins=bins)
    # v4: the map recorder sees the main (test) view only
    test, curve = evaluate(fn, test_env, n_test, progress=cb("testing"), bins=bins, observer=observer)

    # Scalability: score the trained policy on node counts it never saw. Env and
    # agent are both size-agnostic at inference, so this needs no retraining --
    # which is exactly what makes it a fair generalisation probe.
    transfer: Dict[str, float] = {}
    for key, eps_t in splits.items():
        if not key.startswith("transfer_") or not eps_t:
            continue
        size = key.split("_", 1)[1]
        t_env = make_env(cfg, spec, eps_t, seed=seed + 40_000)
        t_metrics, _, = evaluate(fn, t_env, min(n_test, len(eps_t)), bins=1)[:2]
        for m in ("reward_mean", "acceptance_ratio", "mobility_stability_mean",
                  "revenue_to_cost_mean", "handoff_success_rate"):
            transfer[f"tx{size}_{m}"] = t_metrics[m]

    # Second view: the same trained policy on the same test episodes with
    # MAGARL's provisions on (failover and mobility relief), so the table can separate
    # what the policy does from what the provisions do. No retraining.
    provisions: Dict[str, float] = {}
    oc = getattr(cfg, "own_config", None)
    if oc is not None and bool(getattr(oc, "provisions_view", False)):
        p_env = make_env(cfg, spec, splits["test"], seed=seed + 30_000, provisions=True)
        p_metrics, _ = evaluate(fn, p_env, n_test, bins=1)
        provisions = {f"prov_{k}": v for k, v in p_metrics.items()}
    return val, test, curve, transfer, provisions


def result_row(cfg, spec: ModelSpec, seed: int, trained_steps: int, started: float,
               val, test, curve, transfer, provisions) -> Dict[str, Any]:
    row: Dict[str, Any] = {f"test_{k}": v for k, v in test.items()}
    row.update(transfer)
    row.update(provisions)
    row.update({f"val_{k}": v for k, v in val.items()})
    row.update({
        "model": spec.name, "family": spec.family, "algo": spec.algo, "encoder": spec.encoder,
        "temporal": bool(spec.temporal), "masking": bool(spec.masking),
        "prior": spec.prior_mode or "none", "proposed": bool(spec.proposed),
        # policy form (own published form or MAGARL's) and the provisions it ran with
        "own_form": bool(spec.own_config), "own_config": own_config_on(cfg, spec),
        "relief": spec.relief if own_config_on(cfg, spec) else "all",
        "seed": int(seed), "train_steps": int(trained_steps),
        "wall_seconds": round(time.time() - started, 2),
        # convenience aliases so downstream code can address the headline metric
        "reward_mean": test["reward_mean"],
        # Popped out by the caller before the row is written to CSV.
        "_timeseries": curve,
    })
    return row


def rule_policy(cfg, spec: ModelSpec, seed: int) -> Callable:
    """A rule-based policy as a callable. Its generator is seeded from the seed alone and is shared
    by every evaluation of the run, in order, as in a training run."""
    policy = _heuristic_for(spec.name, cfg, own=bool(spec.own_config))
    rng = np.random.default_rng(seed)
    return lambda obs: policy(obs, rng=rng)  # noqa: E731


def agent_policy(agent) -> Callable:
    agent.eval()

    def fn(obs, _a=agent):
        return _a.act(obs, deterministic=True)[0]
    fn.reset_history = agent.reset_history  # type: ignore[attr-defined]
    return fn


def run_variant(cfg, spec: ModelSpec, seed: int, splits: Dict[str, List[EpisodeSpec]],
                train_steps: int, log=print, show_progress: bool = True,
                parallel: bool = False, checkpoint_dir=None, maps_dir=None) -> Dict[str, Any]:
    """Train (or set up the rule), score, and return the result row.

    `checkpoint_dir` (v3): when given, the trained agent is saved there after training and before
    any evaluation (evaluation/checkpoints.py); a rule gets a sidecar only. None saves nothing.
    Saving draws no random number and changes no result.

    `maps_dir` (v4): when given, an observe-only MapRecorder writes the map data of the representative
    test episodes there (evaluation/mapplots.py); None records nothing. No result changes."""
    device = resolve_device(str(cfg.device))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)          # DSAC replay samples with the stdlib module
    started = time.time()

    val_env = make_env(cfg, spec, splits["val"], seed=seed + 20_000)
    test_env = make_env(cfg, spec, splits["test"], seed=seed + 30_000)

    rec = None
    if maps_dir is not None:
        try:
            from evaluation.mapplots import make_recorder
            rec = make_recorder(cfg, spec, seed, splits, maps_dir)
        except Exception as exc:                       # noqa: BLE001 - recording never fails a run
            print(f"  map recording off for {spec.name} seed {seed}: {type(exc).__name__}: {exc}")

    bar = Progress(f"{spec.name} | seed {seed}", max(1, train_steps), enabled=show_progress,
                   force_lines=parallel, log_interval=30.0 if parallel else 15.0)

    if spec.family == "heuristic":
        fn = rule_policy(cfg, spec, seed)
        trained_steps = 0
        if checkpoint_dir is not None:
            save_checkpoint(checkpoint_dir, cfg, spec, seed, None, trained_steps)
        val, test, curve, transfer, provisions = score_policy(cfg, spec, seed, splits, fn,
                                                              val_env, test_env, bar=None, observer=rec)
    else:
        agent = make_agent(cfg, spec, device)
        train_env = make_env(cfg, spec, splits["train"], seed=seed)
        agent.learn(train_env, train_steps, progress=bar.as_callback("training"),
                    reward_fn=training_reward(spec))
        trained_steps = int(train_steps)
        if checkpoint_dir is not None:
            save_checkpoint(checkpoint_dir, cfg, spec, seed, agent, trained_steps)
        fn = agent_policy(agent)
        val, test, curve, transfer, provisions = score_policy(cfg, spec, seed, splits, fn,
                                                              val_env, test_env, bar=bar, observer=rec)

    bar.clear()
    row = result_row(cfg, spec, seed, trained_steps, started, val, test, curve, transfer, provisions)
    log(f"  {spec.name:<38} seed={seed} test_reward={test['reward_mean']:+.4f} "
        f"val_reward={val['reward_mean']:+.4f} acc={test['acceptance_ratio']:.3f} "
        f"handoff={test['handoff_success_rate']:.3f} ({row['wall_seconds']:.0f}s)")
    return row


def load_all_splits(cfg) -> Dict[str, List[EpisodeSpec]]:
    d = str(cfg.data.dir)
    out = {s: load_split(d, s) for s in ("train", "val", "test")}
    for size in (int(x) for x in (getattr(cfg.data, "transfer_node_sizes", None) or [])):
        try:
            out[f"transfer_{size}"] = load_split(d, f"transfer_{size}")
        except FileNotFoundError:
            pass          # dataset predates the probes; the run just skips them
    return out
