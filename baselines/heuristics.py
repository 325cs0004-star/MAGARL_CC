"""Rule-based allocators.

Each policy reads only the observation dict, so it sees exactly what the learned
models see -- no privileged access to environment internals.

node_features columns (12):
    0 cpu  1 storage  2 proc_delay  3 energy  4 reliability
    5 pos_x  6 pos_y  7 speed  8 is_mobile  9 recovery_age
    10 degree  11 path_link_expiration
service_features columns (15):
    0 cpu  1 storage  2 bw  3 delay  4 connectivity  5 priority
    6 duration  7 is_handoff  8 src_x  9 src_y  10 src_mobile  11 remaining
    12 outage  13 hour_sin  14 hour_cos
"""
from __future__ import annotations

import numpy as np

CPU, STORAGE, DELAY, ENERGY, RELIABILITY = 0, 1, 2, 3, 4
POS_X, POS_Y = 5, 6
RECOVERY, DEGREE, LET = 9, 10, 11
R_CPU, R_STORAGE, R_BW, R_DELAY, R_CONN, R_PRIORITY, R_DURATION = 0, 1, 2, 3, 4, 5, 6
R_IS_HANDOFF, R_SRC_X, R_SRC_Y = 7, 8, 9

NEG = -1e9


class HeuristicPolicy:
    name = "heuristic"

    def reset(self) -> None:
        return

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, obs, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        mask = obs["action_mask"]
        n = mask.shape[0] - 1
        valid = mask[:n] > 0.5
        if not valid.any():
            return int(n)
        s = self.score(obs["node_features"], obs["service_features"]).astype(np.float64)
        s[~valid] = NEG
        return int(np.argmax(s))


class RandomAllocator(HeuristicPolicy):
    name = "Random"

    def __call__(self, obs, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        rng = rng or np.random.default_rng()
        mask = obs["action_mask"]
        n = mask.shape[0] - 1
        choices = np.flatnonzero(mask[:n] > 0.5)
        if choices.size == 0:
            return int(n)
        return int(rng.choice(np.append(choices, n)))


class GreedyAllocator(HeuristicPolicy):
    name = "Greedy"

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        return (
            0.45 * x[:, CPU]
            + 0.35 * x[:, STORAGE]
            + 0.20 * x[:, RELIABILITY]
            - 0.20 * x[:, DELAY]
        )


class NodeRankingAllocator(HeuristicPolicy):
    """Resource + topology ranking, including predicted link lifetime."""

    name = "NodeRanking"

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        overload = np.maximum(0.0, req[R_CPU] - x[:, CPU]) + np.maximum(0.0, req[R_STORAGE] - x[:, STORAGE])
        return (
            0.24 * x[:, CPU]
            + 0.20 * x[:, STORAGE]
            + 0.16 * x[:, RELIABILITY]
            + 0.10 * x[:, ENERGY]
            + 0.08 * x[:, DEGREE]
            + 0.22 * x[:, LET]
            - 0.20 * x[:, DELAY]
            - 0.25 * overload
        )


class ShortestPathBestFitAllocator(HeuristicPolicy):
    """Tightest resource fit among low-delay, well-connected nodes."""

    name = "ShortestPath+BestFit"

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        residual = np.abs(x[:, CPU] - req[R_CPU]) + np.abs(x[:, STORAGE] - req[R_STORAGE])
        return (
            1.0 / (1.0 + residual)
            + 0.35 * x[:, RELIABILITY]
            + 0.20 * x[:, LET]
            - 0.45 * x[:, DELAY]
        )


class MobilityAwareAllocator(HeuristicPolicy):
    """Rule-based upper reference for the mobility objective specifically:
    prefer hosts whose predicted link lifetime covers the task duration."""

    name = "MobilityAware(rule)"

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        need = max(float(req[R_DURATION]), 1e-3)
        covers = np.clip(x[:, LET] / need, 0.0, 1.0)
        return (
            0.45 * covers
            + 0.20 * x[:, CPU]
            + 0.15 * x[:, STORAGE]
            + 0.10 * x[:, RELIABILITY]
            - 0.20 * x[:, DELAY]
        )


class AlwaysMigrateAllocator(HeuristicPolicy):
    """AM -- the standard migration-policy upper reference.

    Places every request, new or evicted, on the feasible host nearest the
    request source, so a task follows its source wherever it goes and no
    migration is ever declined. Pairs with NeverMigrate to bracket the migration
    decision: AM pays every migration cost, NM pays every drop. Positions are
    already area-normalised in both feature vectors, so the distance is directly
    comparable.
    """

    name = "AlwaysMigrate"

    def score(self, x: np.ndarray, req: np.ndarray) -> np.ndarray:
        dx = x[:, POS_X] - req[R_SRC_X]
        dy = x[:, POS_Y] - req[R_SRC_Y]
        return -np.sqrt(dx * dx + dy * dy)


class NeverMigrateAllocator(AlwaysMigrateAllocator):
    """NM -- the standard migration-policy lower reference.

    Identical placement rule for a new arrival, but a handoff is always
    rejected: a task placed once is never re-placed, so it dies with its host.
    Isolating the migration decision this way is only meaningful because the
    placement rule is shared with AM.
    """

    name = "NeverMigrate"

    def __call__(self, obs, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        flag = obs.get("request_is_handoff", obs["service_features"][R_IS_HANDOFF])
        if float(flag) > 0.5:
            return int(obs["action_mask"].shape[0] - 1)   # reject: never re-place
        return super().__call__(obs, deterministic=deterministic, rng=rng)


class AdmissionNodeRankingAllocator(NodeRankingAllocator):
    """NodeRanking that may refuse work it cannot host without over-subscribing.

    Every other rule here places whenever anything is feasible, so refusal would
    otherwise be a capability only the learned models have -- and a comparison
    where the baselines cannot express the decision under test is not a
    comparison. `TOLERANCE` is the shortfall it will absorb before refusing;
    0.40 was the best of a sweep over 0.1-0.6 on the validation split.
    """

    name = "NodeRanking+Admission"
    TOLERANCE = 0.40

    def __call__(self, obs, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        mask = obs["action_mask"]
        n = mask.shape[0] - 1
        valid = mask[:n] > 0.5
        if not valid.any():
            return int(n)
        x, req = obs["node_features"], obs["service_features"]
        s = self.score(x, req).astype(np.float64)
        s[~valid] = NEG
        best = int(np.argmax(s))
        shortfall = (max(0.0, float(req[R_CPU]) - float(x[best, CPU]))
                     + max(0.0, float(req[R_STORAGE]) - float(x[best, STORAGE])))
        return int(n) if shortfall > self.TOLERANCE else best


class NodeRankPublishedAllocator(HeuristicPolicy):
    """NodeRanking in its own form (Cheng et al. 2011): the feasible server with the highest
    NodeRank -- free CPU x adjacent bandwidth spread by a random walk over the substrate graph.
    No link lifetime, reliability, energy or route term (those are MAGARL's)."""

    name = "NodeRanking"

    def score(self, x: np.ndarray, req: np.ndarray, obs=None) -> np.ndarray:
        from baselines.published import noderank
        return noderank(x, obs["edge_index"], obs["edge_attr"])

    def __call__(self, obs, deterministic: bool = True, rng: np.random.Generator | None = None) -> int:
        mask = obs["action_mask"]
        n = mask.shape[0] - 1
        # the published node mapping takes only a node that can hold the request (free CPU >= demand)
        valid = (mask[:n] > 0.5) & (obs["node_features"][:, CPU] >= obs["service_features"][R_CPU])
        if not valid.any():
            return int(n)
        s = self.score(obs["node_features"], obs["service_features"], obs).astype(np.float64)
        s[~valid] = NEG
        return int(np.argmax(s))


class GreedyPublishedAllocator(NodeRankPublishedAllocator):
    """Greedy node mapping in its own form (Yu et al. 2008): the feasible server with the most
    free CPU x adjacent bandwidth."""

    name = "Greedy"

    def score(self, x: np.ndarray, req: np.ndarray, obs=None) -> np.ndarray:
        from baselines.published import resource_bandwidth_product
        return resource_bandwidth_product(x, obs["edge_index"], obs["edge_attr"])


# Own configuration (17 Nov 2026): the rule a baseline row uses when spec.own_config is set.
PUBLISHED = {"NodeRanking": NodeRankPublishedAllocator(), "Greedy": GreedyPublishedAllocator()}


HEURISTICS = [
    RandomAllocator(),
    GreedyAllocator(),
    NodeRankingAllocator(),
    ShortestPathBestFitAllocator(),
    MobilityAwareAllocator(),
    AlwaysMigrateAllocator(),
    NeverMigrateAllocator(),
]

class CLPPAdmissionAllocator:
    """The MAGARL prior without learning (30 Sep 2026): the host with the best CLPP score,
    or reject when the reward-consistent admission bias (models/clpp.py, AdmissionPrior) says
    refusing beats the best placement. Isolates what learning adds to MAGARL-A."""

    name = "CLPP+Admission (rule)"

    def __init__(self, cfg):
        from models.clpp import AdmissionPrior, CrossLayerPolicyPrior
        self.prior, self.admission = CrossLayerPolicyPrior(), AdmissionPrior(cfg)

    def __call__(self, obs, deterministic: bool = True, rng=None) -> int:
        import torch
        mask = obs["action_mask"]
        n = mask.shape[0] - 1
        if not (mask[:n] > 0.5).any():
            return n
        t = {"clpp_features": torch.as_tensor(obs["clpp_features"], dtype=torch.float64)[None],
             "service_features": torch.as_tensor(obs["service_features"], dtype=torch.float64)[None],
             "node_features": torch.as_tensor(obs["node_features"], dtype=torch.float64)[None],
             "action_mask": torch.as_tensor(mask, dtype=torch.float64)[None]}
        if float(self.admission(t)[0]) > 0.0:
            return n
        p = self.prior(t["clpp_features"], t["action_mask"])[0, :n].numpy().astype(np.float64)
        p[mask[:n] <= 0.5] = -np.inf
        return int(np.argmax(p))
