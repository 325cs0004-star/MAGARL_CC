"""Declarative description of one comparison variant."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str                       # "heuristic" | "ppo" | "dsac" | "pg"
    algo: str = "ppo"                 # "ppo" | "dsac" | "pg" | "heuristic"
    attr_mode: str = "fixed"          # policy-gradient family: "fixed" | "per_type"
    encoder: str = "gat"              # "mlp" | "gcn" | "graphsage" | "gat"
    temporal: bool = False            # GRU over the graph-embedding history
    masking: bool = True              # feasibility mask on the actor logits
    prior_mode: Optional[str] = None  # "node_ranking" | "greedy" | "bestfit" | None
    prior_weight: float = 0.0
    # Which objective this model *trains* on. Every model is scored on the same
    # metrics; only the training signal differs, so a published baseline
    # optimises what its paper optimises rather than our shaped reward.
    reward_mode: str = "shaped"       # "shaped" | "revenue_cost"
    proposed: bool = False
    # Enhancement E2 (30 Sep 2026): reward-consistent admission bias on the reject logit
    # (models/clpp.py, AdmissionPrior). Only CLPP actors use it.
    admission: bool = False
    # Own configuration : a baseline runs in its own published form and
    # setting, without MAGARL's provisions. own_config=True sets
    # which evicted tasks are re-offered (relief) and gives it the "basic" observation profile;
    # a rule or policy-gradient row also uses its published score or attribute set.
    own_config: bool = False
    relief: str = "all"               # "all" | "mobility" | "none"  (env.iot_env)
    obs_profile: str = "magarl"       # "magarl" | "basic"

    def as_critic(self) -> "ModelSpec":
        """Critic twin: same encoder/temporal wiring, no prior and no masking.

        Masking belongs on the policy; Q-values are estimated for every action
        and the expectation is taken over the masked policy instead.
        """
        return replace(self, prior_mode=None, prior_weight=0.0, masking=False, admission=False)
