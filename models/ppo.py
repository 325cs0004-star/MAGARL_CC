"""Masked PPO actor-critic over the shared backbone."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .core import HistoryBuffer, PolicyBackbone, ValueHead, collate, encode_obs
from .spec import ModelSpec


@dataclass
class Rollout:
    obs: List[Dict[str, np.ndarray]] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    histories: List[np.ndarray] = field(default_factory=list)
    infos: List[dict] = field(default_factory=list)


class PPOAgent(nn.Module):
    def __init__(self, cfg, spec: ModelSpec, node_dim: int, service_dim: int, edge_dim: int, device: torch.device):
        super().__init__()
        self.cfg = cfg
        self.spec = spec
        self.device = device
        self.edge_dim = edge_dim
        self.backbone = PolicyBackbone(cfg, node_dim, service_dim, edge_dim, spec).to(device)
        self.critic = ValueHead(int(cfg.model.hidden_dim)).to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=float(cfg.ppo.lr))
        self.history = HistoryBuffer(int(cfg.model.temporal_history_len), int(cfg.model.hidden_dim))

    # ------------------------------------------------------------------- act
    def reset_history(self) -> None:
        self.history.reset()

    def _window(self, obs_t) -> np.ndarray | None:
        if self.backbone.temporal is None:
            return None
        with torch.no_grad():
            g = self.backbone.graph_embedding(obs_t).squeeze(0).cpu().numpy()
        window = self.history.window(g)
        self.history.push(g)
        return window.astype(np.float32)

    @torch.no_grad()
    def act(self, obs: Dict[str, np.ndarray], deterministic: bool = False):
        # Save and restore, rather than latching eval(): leaving it off meant
        # rollouts were collected with dropout disabled while updates ran with it
        # enabled, a train/collect mismatch DSAC does not have.
        was_training = self.training
        self.eval()
        enc = encode_obs(obs, self.edge_dim)
        obs_t = collate([enc], self.device)
        window = self._window(obs_t)
        hist_t = torch.as_tensor(window, device=self.device).unsqueeze(0) if window is not None else None
        logits = self.backbone.logits(obs_t, hist_t)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        _, graph_emb = self.backbone.encode(obs_t, hist_t)
        value = self.critic(graph_emb)
        if was_training:
            self.train()
        return int(action.item()), float(dist.log_prob(action).item()), float(value.item()), enc, window

    # -------------------------------------------------------------- rollouts
    def collect(self, env, steps: int, progress=None, base: int = 0, total: int = 0,
                reward_fn=None) -> Rollout:
        batch = Rollout()
        obs = env.reset()
        self.reset_history()
        for i in range(steps):
            if progress is not None and i % 32 == 0:
                progress(base + i, total or steps)
            action, logp, value, enc, window = self.act(obs)
            next_obs, reward, done, info = env.step(action)
            if reward_fn is not None:
                reward = reward_fn(reward, info)
            if float(info.get("orchestrator_down", 0.0)) > 0.5:
                # Standby acted, not us. PPO is on-policy, so the sample is
                # dropped rather than stored; note this leaves a one-step gap in
                # the GAE chain, a small bias at realistic outage rates.
                obs = next_obs
                if done:
                    obs = env.reset()
                    self.reset_history()
                continue
            batch.obs.append(enc)
            batch.actions.append(action)
            batch.rewards.append(reward)
            batch.dones.append(done)
            batch.log_probs.append(logp)
            batch.values.append(value)
            batch.infos.append(info)
            if window is not None:
                batch.histories.append(window)
            obs = next_obs
            if done:
                obs = env.reset()
                self.reset_history()
        return batch

    def compute_gae(self, batch: Rollout, last_value: float = 0.0):
        cfg = self.cfg.ppo
        rewards = np.asarray(batch.rewards, dtype=np.float32)
        values = np.asarray(batch.values + [last_value], dtype=np.float32)
        dones = np.asarray(batch.dones, dtype=np.float32)
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + float(cfg.gamma) * values[t + 1] * nonterminal - values[t]
            gae = delta + float(cfg.gamma) * float(cfg.gae_lambda) * nonterminal * gae
            adv[t] = gae
        returns = adv + values[:-1]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return (
            torch.as_tensor(adv, dtype=torch.float32, device=self.device),
            torch.as_tensor(returns, dtype=torch.float32, device=self.device),
        )

    # ---------------------------------------------------------------- update
    def update(self, batch: Rollout) -> Dict[str, float]:
        self.train()
        cfg = self.cfg.ppo
        obs_t = collate(batch.obs, self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.long, device=self.device)
        old_logp = torch.as_tensor(batch.log_probs, dtype=torch.float32, device=self.device)
        adv, returns = self.compute_gae(batch)
        histories = (
            torch.as_tensor(np.stack(batch.histories), dtype=torch.float32, device=self.device)
            if batch.histories else None
        )

        n = len(actions)
        idxs = np.arange(n)
        stats: Dict[str, float] = {}
        stop = False
        for _ in range(int(cfg.epochs)):
            if stop:
                break
            np.random.shuffle(idxs)
            for start in range(0, n, int(cfg.minibatch_size)):
                mb = idxs[start : start + int(cfg.minibatch_size)]
                mb_obs = {k: v[mb] for k, v in obs_t.items()}
                mb_hist = histories[mb] if histories is not None else None

                logits = self.backbone.logits(mb_obs, mb_hist)
                dist = Categorical(logits=logits)
                logp = dist.log_prob(actions[mb])
                entropy = dist.entropy()
                _, graph_emb = self.backbone.encode(mb_obs, mb_hist)
                values = self.critic(graph_emb)

                ratio = torch.exp(logp - old_logp[mb])
                surr1 = ratio * adv[mb]
                surr2 = torch.clamp(ratio, 1 - float(cfg.clip_range), 1 + float(cfg.clip_range)) * adv[mb]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.functional.mse_loss(values, returns[mb])
                loss = actor_loss + float(cfg.value_coef) * critic_loss - float(cfg.entropy_coef) * entropy.mean()

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), float(cfg.max_grad_norm))
                self.optimizer.step()

                approx_kl = float((old_logp[mb] - logp).mean().item())
                stats = {
                    "loss": float(loss.item()),
                    "actor_loss": float(actor_loss.item()),
                    "critic_loss": float(critic_loss.item()),
                    "entropy": float(entropy.mean().item()),
                    "kl": approx_kl,
                }
                # Break out of *both* loops, not just the minibatch loop.
                if approx_kl > float(cfg.target_kl):
                    stop = True
                    break
        return stats

    # ------------------------------------------------------------ checkpoint (v3)
    def checkpoint_state(self) -> Dict[str, Any]:
        """Everything that is learned, as CPU copies (evaluation/checkpoints.py). Reads state only:
        no random number is drawn, so saving cannot change a later result."""
        cp = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}  # noqa: E731
        return {"backbone": cp(self.backbone), "critic": cp(self.critic)}

    def load_checkpoint_state(self, state: Dict[str, Any]) -> None:
        self.backbone.load_state_dict(state["backbone"])
        self.critic.load_state_dict(state["critic"])

    # ------------------------------------------------------------ checkpoint
    def save(self, path) -> None:
        torch.save({"backbone": self.backbone.state_dict(),
                    "critic": self.critic.state_dict()}, path)

    def load(self, path, map_location=None) -> None:
        ck = torch.load(path, map_location=map_location or self.device)
        self.backbone.load_state_dict(ck["backbone"])
        self.critic.load_state_dict(ck["critic"])

    # ----------------------------------------------------------------- train
    def learn(self, env, total_steps: int, progress: Any = None, reward_fn=None) -> None:
        """`progress(done, total, phase)` is called periodically if given."""
        step = 0
        rollout_steps = int(self.cfg.ppo.rollout_steps)
        while step < total_steps:
            take = min(rollout_steps, total_steps - step)
            batch = self.collect(env, take, progress=progress, base=step, total=total_steps,
                                 reward_fn=reward_fn)
            if progress is not None:
                progress(step + take, total_steps, "optimising")
            self.update(batch)
            step += take
            if progress is not None:
                progress(step, total_steps, "collecting")
