"""Discrete Soft Actor-Critic over the shared backbone.

This is the learning rule behind the proposed MAGARL GAT+GRU+DSAC+CLPP
model.  Three points of the implementation matter:

1. **Entropy target sign.**  Discrete entropy is always >= 0, so discrete SAC
   needs a *positive* target entropy. A target <= 0 would drive `log_alpha`
   towards -inf and remove the entropy bonus.

2. **Temporal history in the update.**  Histories are stored in the replay
   buffer and replayed with their transition, so the GRU sees the same window
   when learning as when acting.

3. **Observation aliasing in the mask** is handled in `core.apply_action_mask`.
"""
from __future__ import annotations

import copy
import math
import random
from collections import deque
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .core import HistoryBuffer, PolicyBackbone, collate, encode_obs
from .spec import ModelSpec

Transition = Tuple[Dict[str, np.ndarray], Any, int, float, Dict[str, np.ndarray], Any, bool]


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer: Deque[Transition] = deque(maxlen=int(capacity))

    def __len__(self) -> int:
        return len(self.buffer)

    def add(self, *transition: Any) -> None:
        self.buffer.append(tuple(transition))  # type: ignore[arg-type]

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buffer, min(int(batch_size), len(self.buffer)))


class DSACAgent(nn.Module):
    def __init__(self, cfg, spec: ModelSpec, node_dim: int, service_dim: int, edge_dim: int, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.device = device
        self.edge_dim = edge_dim
        d = cfg.dsac

        critic_spec = spec.as_critic()
        actor_class = PolicyBackbone
        if spec.prior_mode == "clpp":
            from .clpp import CLPPActorBackbone
            actor_class = CLPPActorBackbone
        self.actor = actor_class(cfg, node_dim, service_dim, edge_dim, spec).to(device)
        self.q1 = PolicyBackbone(cfg, node_dim, service_dim, edge_dim, critic_spec).to(device)
        self.q2 = PolicyBackbone(cfg, node_dim, service_dim, edge_dim, critic_spec).to(device)
        self.q1_target = copy.deepcopy(self.q1).to(device)
        self.q2_target = copy.deepcopy(self.q2).to(device)
        for p in list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(d.lr))
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=float(d.lr))
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=float(d.lr))

        self.auto_alpha = bool(d.automatic_entropy_tuning)
        self.log_alpha = torch.tensor(math.log(float(d.alpha)), device=device, requires_grad=self.auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=float(d.lr)) if self.auto_alpha else None

        self.replay = ReplayBuffer(int(d.replay_size))
        self.history = HistoryBuffer(int(cfg.model.temporal_history_len), int(cfg.model.hidden_dim))

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def reset_history(self) -> None:
        self.history.reset()

    # ------------------------------------------------------------------- act
    def _window(self, obs_t) -> np.ndarray | None:
        if self.actor.temporal is None:
            return None
        with torch.no_grad():
            g = self.actor.graph_embedding(obs_t).squeeze(0).cpu().numpy()
        window = self.history.window(g)
        self.history.push(g)
        return window.astype(np.float32)

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray], deterministic: bool = False):
        was_training = self.actor.training
        self.actor.eval()
        enc = encode_obs(obs, self.edge_dim)
        obs_t = collate([enc], self.device)
        window = self._window(obs_t)
        hist_t = torch.as_tensor(window, device=self.device).unsqueeze(0) if window is not None else None
        logits = self.actor.logits(obs_t, hist_t)
        probs = torch.softmax(logits, dim=-1)
        action = int(torch.argmax(probs, dim=-1).item()) if deterministic else int(Categorical(probs=probs).sample().item())
        if was_training:
            self.actor.train()
        return action, enc, window

    # ---------------------------------------------------------------- update
    def _policy(self, obs: Dict[str, torch.Tensor], hist: torch.Tensor | None):
        logits = self.actor.logits(obs, hist)
        return torch.softmax(logits, dim=-1), torch.log_softmax(logits, dim=-1)

    def _stack_hist(self, windows: List[Any]) -> torch.Tensor | None:
        if self.actor.temporal is None or windows[0] is None:
            return None
        return torch.as_tensor(np.stack(windows), dtype=torch.float32, device=self.device)

    def update(self) -> Dict[str, float]:
        d = self.cfg.dsac
        if len(self.replay) < int(d.min_replay_size):
            return {"skipped": 1.0}
        self.actor.train(); self.q1.train(); self.q2.train()

        batch = self.replay.sample(int(d.batch_size))
        obs_l, hist_l, actions, rewards, next_obs_l, next_hist_l, dones = zip(*batch)
        obs = collate(list(obs_l), self.device)
        next_obs = collate(list(next_obs_l), self.device)
        hist = self._stack_hist(list(hist_l))
        next_hist = self._stack_hist(list(next_hist_l))
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(-1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(-1)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(-1)

        with torch.no_grad():
            next_probs, next_logp = self._policy(next_obs, next_hist)
            next_q = torch.min(self.q1_target.logits(next_obs, next_hist), self.q2_target.logits(next_obs, next_hist))
            # Invalid actions already carry probability ~0 from the mask, so the
            # expectation needs no extra renormalisation (which in the original
            # left `log_probs` inconsistent with the renormalised `probs`).
            target_v = (next_probs * (next_q - self.alpha.detach() * next_logp)).sum(dim=-1, keepdim=True)
            target_q = rewards_t + (1.0 - dones_t) * float(d.gamma) * target_v

        q1_pred = self.q1.logits(obs, hist).gather(1, actions_t)
        q2_pred = self.q2.logits(obs, hist).gather(1, actions_t)
        q1_loss = F.mse_loss(q1_pred, target_q)
        q2_loss = F.mse_loss(q2_pred, target_q)

        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        nn.utils.clip_grad_norm_(self.q1.parameters(), float(d.grad_clip_norm))
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        nn.utils.clip_grad_norm_(self.q2.parameters(), float(d.grad_clip_norm))
        self.q2_opt.step()

        probs, logp = self._policy(obs, hist)
        with torch.no_grad():
            q_min = torch.min(self.q1.logits(obs, hist), self.q2.logits(obs, hist))
        actor_loss = (probs * (self.alpha.detach() * logp - q_min)).sum(dim=-1).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), float(d.grad_clip_norm))
        self.actor_opt.step()

        alpha_loss = torch.zeros((), device=self.device)
        entropy = -(probs.detach() * logp.detach()).sum(dim=-1).mean()
        if self.auto_alpha and self.alpha_opt is not None:
            valid = obs["action_mask"].sum(dim=-1).mean().clamp(min=2.0)
            # POSITIVE target: push the policy *towards* this entropy level.
            target_entropy = float(d.target_entropy_scale) * torch.log(valid)
            alpha_loss = -(self.log_alpha * (target_entropy - entropy).detach())
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()

        self._soft_update()
        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "alpha_loss": float(alpha_loss.item()),
            "entropy": float(entropy.item()),
        }

    def _soft_update(self) -> None:
        tau = float(self.cfg.dsac.tau)
        with torch.no_grad():
            for net, target in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
                for p, tp in zip(net.parameters(), target.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

    # ------------------------------------------------------------ checkpoint (v3)
    def checkpoint_state(self) -> Dict[str, Any]:
        """Everything that is learned, as CPU copies (evaluation/checkpoints.py): the actor (with the
        CLPP weights buffer and the admission prior, where present), both critics and their targets,
        and log_alpha, which is a bare tensor and not a parameter. Reads state only: no random
        number is drawn, so saving cannot change a later result."""
        cp = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}  # noqa: E731
        return {"actor": cp(self.actor), "q1": cp(self.q1), "q2": cp(self.q2),
                "q1_target": cp(self.q1_target), "q2_target": cp(self.q2_target),
                "log_alpha": self.log_alpha.detach().cpu().clone()}

    def load_checkpoint_state(self, state: Dict[str, Any]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.q1.load_state_dict(state["q1"]); self.q2.load_state_dict(state["q2"])
        self.q1_target.load_state_dict(state["q1_target"]); self.q2_target.load_state_dict(state["q2_target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))

    # ------------------------------------------------------------ checkpoint
    def save(self, path) -> None:
        # log_alpha is a bare tensor, not a Parameter, so it is stored explicitly.
        torch.save({"actor": self.actor.state_dict(), "q1": self.q1.state_dict(),
                    "q2": self.q2.state_dict(), "log_alpha": self.log_alpha.detach().cpu()}, path)

    def load(self, path, map_location=None) -> None:
        ck = torch.load(path, map_location=map_location or self.device)
        self.actor.load_state_dict(ck["actor"])
        self.q1.load_state_dict(ck["q1"]); self.q2.load_state_dict(ck["q2"])
        self.q1_target.load_state_dict(ck["q1"]); self.q2_target.load_state_dict(ck["q2"])
        with torch.no_grad():
            self.log_alpha.copy_(ck["log_alpha"].to(self.device))

    # ----------------------------------------------------------------- train
    def learn(self, env, total_steps: int, progress: Any = None, reward_fn=None) -> None:
        """`progress(done, total, phase)` is called periodically if given."""
        obs = env.reset()
        self.reset_history()
        updates = max(1, int(self.cfg.dsac.updates_per_step))
        update_every = max(1, int(getattr(self.cfg.dsac, "update_every", 1)))
        for step in range(1, int(total_steps) + 1):
            action, enc, window = self.act(obs)
            next_obs, reward, done, info = env.step(action)
            if reward_fn is not None:
                reward = reward_fn(reward, info)
            # While the primary orchestrator is down the standby chooses, so the
            # applied action is not this agent's. Learning from it would credit
            # the policy for a decision it did not make.
            lost_control = float(info.get("orchestrator_down", 0.0)) > 0.5
            next_enc = encode_obs(next_obs, self.edge_dim)
            # The next-state window is the acting window shifted by one, which is
            # what the target networks need to see.
            next_window = None
            if window is not None:
                next_window = np.concatenate([window[1:], window[-1:]], axis=0)
            if not lost_control:
                self.replay.add(enc, window, action, reward, next_enc, next_window, done)
            if step % update_every == 0:
                for _ in range(updates):
                    self.update()
            obs = next_obs
            if done:
                obs = env.reset()
                self.reset_history()
            if progress is not None and step % 25 == 0:
                warming = len(self.replay) < int(self.cfg.dsac.min_replay_size)
                progress(step, total_steps, "filling replay" if warming else "training")
