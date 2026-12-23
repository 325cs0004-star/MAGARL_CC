"""Policy-gradient allocator over an extracted node-attribute matrix.

This is the model family used by the softwarised-resource line of work -- Cao
et al., "An Intelligent Softwarized Resource Management and Allocation Framework
for Services with Personalized Intentions in 6G-Enabled IoT Networks", IEEE
Internet of Things Journal 2025 -- and by the RL-IoT method it compares against.

It is deliberately *not* built on `PolicyBackbone`. The point of including it is
that it represents a different architectural bet: a per-node attribute vector
scored by a small shared MLP, with no graph convolution and no temporal memory,
trained with REINFORCE against the revenue-to-cost ratio rather than the shaped
reward. If the graph encoder and the GRU earn their place, this is the row that
shows it.

The two variants differ only in which node attributes reach the network:

  * ``fixed``    -- one fixed, CPU-centric column set for every service. This is
                    RL-IoT, which "adopts the fixed attributes throughout the
                    whole training and testing stages".
  * ``per_type`` -- the column set is chosen by service type, classified by
                    comparing the request's mean resource demand against
                    thresholds. This is Intell-Per-IoT, whose stated advantage
                    over RL-IoT is exactly that "different type corresponds to
                    different topology attributes".

Neither variant chooses to reject: a service is placed if any host is feasible,
and counts as failed otherwise. That matches the paper, where allocation either
succeeds or the service is dropped -- there is no admission decision.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .spec import ModelSpec

# Node-feature columns, mirroring env.iot_env._node_features.
CPU, STORAGE, PROC_DELAY, ENERGY, RELIABILITY = 0, 1, 2, 3, 4
POS_X, POS_Y, SPEED, IS_MOBILE, RECOVERY, DEGREE, LET = 5, 6, 7, 8, 9, 10, 11

# Attribute sets. "light" services are small and short, so reachability decides;
# "heavy" ones are large and long-lived, so capacity and reliability decide.
ATTRS: Dict[str, Tuple[int, ...]] = {
    "fixed":  (CPU,),
    "light":  (CPU, STORAGE, PROC_DELAY, DEGREE, LET),
    "medium": (CPU, STORAGE, PROC_DELAY, RELIABILITY, DEGREE),
    "heavy":  (CPU, STORAGE, RELIABILITY, ENERGY, PROC_DELAY),
}
R_CPU, R_STORAGE, R_BW = 0, 1, 2
R_DELAY, R_CONN = 3, 4


class PGAgent(nn.Module):
    def __init__(self, cfg, spec: ModelSpec, node_dim: int, service_dim: int,
                 edge_dim: int, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.device = device
        self.node_dim = int(node_dim)
        p = cfg.pg
        hidden = int(p.hidden_dim)
        # Own configuration (17 Nov 2026): the published input -- the attribute matrix of four
        # normalised topology/resource attributes per node (Cao et al. 2025, Expr. (7)-(8); RL-IoT's
        # fixed set), with no request vector and none of MAGARL's cross-layer columns.
        self.own = bool(getattr(spec, "own_config", False)) and bool(getattr(p, "own_attributes", True))
        self.delay_low = float(getattr(p, "delay_low", 0.25))
        self.conn_high = float(getattr(p, "conn_high", 0.25))
        in_dim = 4 if self.own else self.node_dim + int(service_dim)
        # The network always sees a full-width node vector; attribute extraction
        # zeroes the columns this service type does not use. Keeping the width
        # fixed is what lets one network serve every service type.
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        ).to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(p.lr))
        self.update_every = max(1, int(p.update_every))
        self.momentum = float(p.baseline_momentum)
        self.grad_clip = float(p.grad_clip_norm)
        self.t_low, self.t_high = float(p.type_low), float(p.type_high)
        self.baseline = 0.0

    # ------------------------------------------------------- attribute matrix
    def _service_type(self, service: np.ndarray) -> str:
        """Classify by mean resource demand, as the paper's classifier does."""
        if self.spec.attr_mode == "fixed":
            return "fixed"
        demand = float(np.mean([service[R_CPU], service[R_STORAGE], service[R_BW]]))
        if demand < self.t_low:
            return "light"
        return "medium" if demand < self.t_high else "heavy"

    def _cao_class(self, service: np.ndarray) -> str:
        """Cao et al.'s service classes, decided from the request's own requirements (in this
        order): high-resource (mean CPU/storage/bandwidth demand at least pg.type_high), low-delay
        (latency budget at most pg.delay_low s), multi-connectivity (connectivity requirement at
        least pg.conn_high), otherwise the paper's 'other' class."""
        demand = float(np.mean([service[R_CPU], service[R_STORAGE], service[R_BW]]))
        if demand >= self.t_high:
            return "high_resource"
        if float(service[R_DELAY]) <= self.delay_low:
            return "low_delay"
        if float(service[R_CONN]) >= self.conn_high:
            return "multi_connectivity"
        return "other"

    def _matrix(self, obs: Dict[str, np.ndarray]) -> torch.Tensor:
        if self.own:
            from baselines.published import CAO_SETS, RL_IOT_SET, attribute_matrix, topology_attributes
            attrs = topology_attributes(obs["node_features"], obs["edge_index"], obs["edge_attr"])
            names = (RL_IOT_SET if self.spec.attr_mode == "fixed"
                     else CAO_SETS[self._cao_class(np.asarray(obs["service_features"], dtype=np.float32))])
            return torch.as_tensor(attribute_matrix(names, attrs), device=self.device)
        nodes = np.asarray(obs["node_features"], dtype=np.float32)
        service = np.asarray(obs["service_features"], dtype=np.float32)
        keep = np.zeros(self.node_dim, dtype=np.float32)
        keep[list(ATTRS[self._service_type(service)])] = 1.0
        extracted = nodes * keep[None, :]
        broadcast = np.repeat(service[None, :], nodes.shape[0], axis=0)
        return torch.as_tensor(np.concatenate([extracted, broadcast], axis=1),
                               device=self.device)

    def _logits(self, obs: Dict[str, np.ndarray]) -> Tuple[torch.Tensor, np.ndarray]:
        scores = self.net(self._matrix(obs)).squeeze(-1)
        mask = np.asarray(obs["action_mask"], dtype=np.float32)[: scores.shape[0]]
        if self.own:
            # Cao et al.'s Filtering Layer: only nodes whose free CPU and storage cover the demand
            nodes = np.asarray(obs["node_features"], dtype=np.float32)
            svc = np.asarray(obs["service_features"], dtype=np.float32)
            room = (nodes[:, CPU] >= svc[R_CPU]) & (nodes[:, STORAGE] >= svc[R_STORAGE])
            mask = mask * room.astype(np.float32)
        valid = torch.as_tensor(mask > 0.5, device=self.device)
        return scores.masked_fill(~valid, float("-inf")), mask

    # ------------------------------------------------------------------- act
    def reset_history(self) -> None:      # no temporal state; kept for the runner
        return

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray], deterministic: bool = False):
        logits, mask = self._logits(obs)
        if mask.sum() < 0.5:                       # nothing feasible -> forced reject
            return int(obs["action_mask"].shape[0] - 1), None
        if deterministic:
            return int(torch.argmax(logits).item()), None
        dist = torch.distributions.Categorical(logits=logits)
        return int(dist.sample().item()), None

    def _act_train(self, obs: Dict[str, np.ndarray]):
        logits, mask = self._logits(obs)
        if mask.sum() < 0.5:
            return int(obs["action_mask"].shape[0] - 1), None
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    # ----------------------------------------------------------------- train
    def _update(self, batch: List[Tuple[torch.Tensor, float]]) -> None:
        if not batch:
            return
        logps = torch.stack([b[0] for b in batch])
        rewards = torch.tensor([b[1] for b in batch], device=self.device, dtype=torch.float32)
        # Running-mean baseline: REINFORCE on a bounded, always-positive reward
        # has no gradient signal without one, since every action looks good.
        self.baseline = self.momentum * self.baseline + (1.0 - self.momentum) * float(rewards.mean())
        loss = -(logps * (rewards - self.baseline)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
        self.optimizer.step()

    def learn(self, env, total_steps: int, progress: Any = None, reward_fn=None) -> None:
        """`progress(done, total, phase)` is called periodically if given.

        `reward_fn(reward, info)` supplies the training signal; the runner passes
        revenue-to-cost for this family, which is the objective its paper states.
        """
        self.train()
        if reward_fn is None:
            reward_fn = lambda r, i: float(i.get("revenue_to_cost", 0.0))  # noqa: E731
        obs = env.reset()
        batch: List[Tuple[torch.Tensor, float]] = []
        for step in range(int(total_steps)):
            action, logp = self._act_train(obs)
            obs, reward, done, info = env.step(action)
            # The standby's decisions are not this agent's to learn from.
            if logp is not None and float(info.get("orchestrator_down", 0.0)) <= 0.5:
                batch.append((logp, reward_fn(reward, info)))
            if len(batch) >= self.update_every:
                self._update(batch)
                batch = []
            if done:
                obs = env.reset()
            if progress is not None and step % 25 == 0:
                progress(step, total_steps, "training")
        self._update(batch)

    # ------------------------------------------------------------ checkpoint (v3)
    def checkpoint_state(self) -> Dict[str, Any]:
        """Everything that is learned, as CPU copies (evaluation/checkpoints.py). Reads state only:
        no random number is drawn, so saving cannot change a later result."""
        return {"net": {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()},
                "baseline": float(self.baseline)}

    def load_checkpoint_state(self, state: Dict[str, Any]) -> None:
        self.net.load_state_dict(state["net"])
        self.baseline = float(state["baseline"])

    # ------------------------------------------------------------ checkpoint
    def save(self, path: str) -> None:
        torch.save({"net": self.net.state_dict()}, path)

    def load(self, path: str) -> None:
        self.net.load_state_dict(torch.load(path, map_location=self.device)["net"])
