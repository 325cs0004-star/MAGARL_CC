"""Policy sets selected by experiment.policy_set.

| policy_set | Policies | Status |
|---|---|---|
| own9 | 9: NodeRanking, Greedy, RL-IoT (PG), Intell-Per-IoT (PG), GAT+PPO, Hybrid GAT+PPO+NodeRanking, GAT+DSAC, GAT+GRU+DSAC, MAGARL | default |
| own11 | own9 plus AlwaysMigrate and NeverMigrate | selectable |
| letter15 | 15 policies below | selectable; historical reproduction |

The letter15 set has 15 policies. Only MAGARL uses internal CLPP. This is a restricted
benchmark, not evidence of superiority over methods it leaves out.

The set is deliberately small: every row either establishes a floor,
represents prior work, or removes exactly one component from the proposed model.

| Role | Model | Answers |
|---|---|---|
| floor | Random | is any structure being learned at all? |
| classical | Greedy | does a naive resource rule suffice? |
| classical | ShortestPath+BestFit | does the standard bin-packing rule suffice? |
| strong heuristic | NodeRanking | does a *good* rule suffice? |
| mobility reference | MobilityAware | does a rule built for the mobility objective suffice? |
| migration upper ref | AlwaysMigrate | what does re-placing every evicted task cost? |
| migration lower ref | NeverMigrate | what does never re-placing one cost? |
| prior graph-RL | GAT+PPO+Masking+Reward | does the published-style approach suffice? |
| published prior | RL-IoT | does a plain PG allocator on fixed attributes suffice? |
| published prior | Intell-Per-IoT | does the current published method suffice? |
| recurrent PPO | GAT+GRU+PPO | does recurrence with PPO suffice? |
| prior hybrid | Hybrid GAT+PPO+NodeRankingPrior | does the prior help without SAC/GRU? |
| ablation −GRU −prior | GAT+DSAC | what does the bare SAC agent achieve? |
| ablation −prior | GAT+GRU+DSAC | what does the GRU add? |
| **proposed** | MAGARL GAT+GRU+DSAC+CLPP | internal actor guidance |

This subset does not isolate the GRU effect with the prior enabled.

AlwaysMigrate and NeverMigrate are the migration-policy pair this literature
reports almost universally (AM re-places on the nearest feasible host, NM
rejects every handoff). They share one placement rule, so the only thing between
them is the migration decision, and they bracket what any learned policy's
handoff behaviour is worth.
"""
from __future__ import annotations

from typing import List

from models.spec import ModelSpec

PROPOSED_NAME = "MAGARL GAT+GRU+DSAC+CLPP"
# Enhanced variants (30 Sep 2026), registered only with model.enhanced_variants: true.
LITE_NAME = "MAGARL-Lite GAT+DSAC+CLPP"                  # E1: no GRU
ADM_NAME = "MAGARL-A GAT+GRU+DSAC+CLPP+Adm"              # E2: admission bias
LITE_ADM_NAME = "MAGARL-Lite-A GAT+DSAC+CLPP+Adm"        # E1 + E2
CLPP_ADM_RULE = "CLPP+Admission (rule)"                  # the same prior and bias, no learning


OWN9_DROPPED = ("AlwaysMigrate", "NeverMigrate")


def all_specs(cfg) -> List[ModelSpec]:
    pset = str(getattr(cfg.experiment, "policy_set", "letter15"))
    if pset in ("own11", "own9"):
        base = own_config_specs(cfg)
        if pset == "own9":     # own9 leaves out AlwaysMigrate and NeverMigrate
            base = [s for s in base if s.name not in OWN9_DROPPED]
        return base + (enhanced_specs(cfg) if bool(getattr(cfg.model, "enhanced_variants", False)) else [])
    w = float(cfg.model.prior_weight)
    return [
        # -- reference floors and rule-based allocators ----------------------
        ModelSpec("Random", "heuristic", algo="heuristic"),
        ModelSpec("Greedy", "heuristic", algo="heuristic"),
        ModelSpec("ShortestPath+BestFit", "heuristic", algo="heuristic"),
        ModelSpec("NodeRanking", "heuristic", algo="heuristic"),
        ModelSpec("MobilityAware(rule)", "heuristic", algo="heuristic"),
        # -- migration-policy references (AM / NM) ---------------------------
        ModelSpec("AlwaysMigrate", "heuristic", algo="heuristic"),
        ModelSpec("NeverMigrate", "heuristic", algo="heuristic"),
        # -- published policy-gradient methods (Cao et al., IEEE IoT-J 2025) --
        # No graph convolution, no temporal memory, trained on revenue-to-cost.
        # These are the rows that say whether the encoder and the GRU are earning
        # their place, rather than just being present.
        ModelSpec("RL-IoT (PG, fixed attrs)", "pg", algo="pg", attr_mode="fixed",
                  reward_mode="revenue_cost"),
        ModelSpec("Intell-Per-IoT (PG, typed attrs)", "pg", algo="pg", attr_mode="per_type",
                  reward_mode="revenue_cost"),
        # -- prior learned approaches ----------------------------------------
        ModelSpec("GAT+PPO+Masking+Reward", "ppo", encoder="gat", temporal=False,
                  masking=True),
        ModelSpec("GAT+GRU+PPO (previous proposal)", "ppo", encoder="gat", temporal=True,
                  masking=True),
        ModelSpec("Hybrid GAT+PPO+NodeRankingPrior", "ppo", encoder="gat", temporal=False,
                  masking=True, prior_mode="node_ranking", prior_weight=w),
        # -- the proposed model and its ablation ladder -----------------------
        ModelSpec("GAT+DSAC", "dsac", algo="dsac", encoder="gat", temporal=False, masking=True),
        ModelSpec("GAT+GRU+DSAC", "dsac", algo="dsac", encoder="gat", temporal=True, masking=True),
        ModelSpec(PROPOSED_NAME, "dsac", algo="dsac", encoder="gat", temporal=True, masking=True,
                  prior_mode="clpp", prior_weight=w, proposed=True),
    ] + (enhanced_specs(cfg) if bool(getattr(cfg.model, "enhanced_variants", False)) else [])


def enhanced_specs(cfg) -> List[ModelSpec]:
    """E1 (no GRU), E2 (reward-consistent admission bias) and the rule that isolates learning."""
    w = float(cfg.model.prior_weight)
    return [
        ModelSpec(LITE_NAME, "dsac", algo="dsac", encoder="gat", temporal=False, masking=True,
                  prior_mode="clpp", prior_weight=w),
        ModelSpec(ADM_NAME, "dsac", algo="dsac", encoder="gat", temporal=True, masking=True,
                  prior_mode="clpp", prior_weight=w, admission=True),
        ModelSpec(LITE_ADM_NAME, "dsac", algo="dsac", encoder="gat", temporal=False, masking=True,
                  prior_mode="clpp", prior_weight=w, admission=True),
        ModelSpec(CLPP_ADM_RULE, "heuristic", algo="heuristic", prior_mode="clpp"),
    ]


def own_config_specs(cfg) -> List[ModelSpec]:
    """The 11-policy comparison; own9 is this list minus
    AlwaysMigrate and NeverMigrate (filtered in all_specs, same specs and order).

    Baselines in their own configuration (own_config): published scores and attribute sets, their
    own training objective (revenue-to-cost for every learned baseline), the basic observation
    without MAGARL's cross-layer columns, and no re-offer of evicted tasks except by the
    policy's own rule (AlwaysMigrate re-allocates tasks whose route broke). The two ablations keep
    MAGARL's configuration, so they isolate the prior and the recurrent context only.
    Removed from the 15-policy set: Random, ShortestPath+BestFit, MobilityAware(rule) and
    GAT+GRU+PPO. The set was fixed before any result."""
    w = float(cfg.model.prior_weight)
    own = dict(own_config=True, obs_profile="basic", relief="none")
    return [
        ModelSpec("NodeRanking", "heuristic", algo="heuristic", **own),
        ModelSpec("Greedy", "heuristic", algo="heuristic", **own),
        ModelSpec("AlwaysMigrate", "heuristic", algo="heuristic",
                  **{**own, "relief": "mobility"}),
        ModelSpec("NeverMigrate", "heuristic", algo="heuristic", **own),
        ModelSpec("RL-IoT (PG, fixed attrs)", "pg", algo="pg", attr_mode="fixed",
                  reward_mode="revenue_cost", **own),
        ModelSpec("Intell-Per-IoT (PG, typed attrs)", "pg", algo="pg", attr_mode="per_type",
                  reward_mode="revenue_cost", **own),
        ModelSpec("GAT+PPO+Masking+Reward", "ppo", encoder="gat", temporal=False, masking=True,
                  reward_mode="revenue_cost", **own),
        ModelSpec("Hybrid GAT+PPO+NodeRankingPrior", "ppo", encoder="gat", temporal=False,
                  masking=True, prior_mode="noderank", prior_weight=w,
                  reward_mode="revenue_cost", **own),
        ModelSpec("GAT+DSAC", "dsac", algo="dsac", encoder="gat", temporal=False, masking=True),
        ModelSpec("GAT+GRU+DSAC", "dsac", algo="dsac", encoder="gat", temporal=True, masking=True),
        ModelSpec(PROPOSED_NAME, "dsac", algo="dsac", encoder="gat", temporal=True, masking=True,
                  prior_mode="clpp", prior_weight=w, proposed=True),
    ]


def learned_specs(cfg) -> List[ModelSpec]:
    return [s for s in all_specs(cfg) if s.family != "heuristic"]
