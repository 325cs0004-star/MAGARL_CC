"""Fixed Cross-Layer Policy Prior inside the proposed DSAC actor only."""
import torch
from torch import nn
from .core import PolicyBackbone, apply_action_mask

FEATURE_NAMES = ("available_cpu", "available_storage", "reliability", "energy",
                 "normalized_degree", "normalized_route_let", "processing_delay",
                 "route_delay", "resource_shortfall", "expected_route_loss")


class CrossLayerPolicyPrior(nn.Module):
    def __init__(self):
        super().__init__()
        # Left-to-right mixed precision mirrors the original NumPy score.
        # Buffers consume no RNG draws and do not add trainable parameters.
        self.register_buffer("weights", torch.tensor(
            [.24, .20, .16, .10, .08, .22, -.20, -.25, -.25, -.15], dtype=torch.float64))

    def forward(self, features, mask):
        if features.ndim != 3 or features.shape[-1] != 10:
            raise ValueError("CLPP requires [batch, hosts, 10] measurements")
        b, n, _ = features.shape
        if n < 1 or mask.shape != (b, n + 1):
            raise ValueError("CLPP requires a host-plus-reject mask")
        if not torch.isfinite(features).all() or not torch.isfinite(mask).all():
            raise ValueError("Nonfinite CLPP inputs")
        x = features.to(torch.float64)
        score = x[..., 0] * self.weights[0]
        for k in range(1, 10):
            # Legacy degrees() returns float32. Its weighted degree term rounds
            # in float32 before addition to the float64 resource score.
            term = ((x[..., k].float() * self.weights[k].float()).double()
                    if k == 4 else x[..., k] * self.weights[k])
            score = score + term
        valid = mask[:, :n] > .5
        any_host = valid.any(-1, keepdim=True)
        lo = score.masked_fill(~valid, float('inf')).amin(-1, keepdim=True)
        hi = score.masked_fill(~valid, -float('inf')).amax(-1, keepdim=True)
        lo = torch.where(any_host, lo, torch.zeros_like(lo))
        hi = torch.where(any_host, hi, torch.zeros_like(hi))
        span = hi - lo
        prior = (score - lo) / span.clamp_min(1e-9)
        prior = torch.where(span < 1e-9, torch.full_like(prior, .5), prior)
        prior = torch.where(valid, prior.clamp(0, 1), torch.zeros_like(prior))
        return torch.cat([prior, (~any_host).to(prior.dtype)], -1).to(torch.float32)


class AdmissionPrior(nn.Module):
    """Enhancement E2 (30 Sep 2026): a reward-consistent admission bias for the reject logit.

    For every feasible host h it estimates the one-step placement reward from the reward's
    own weights (configs/default.yaml `reward`, env/iot_env.py `_apply_action`):

        A_h = accept + priority_bonus*q + degraded_resilience*F + H*(handoff_success
              + restore_speed*exp(-outage/restore_tau)) - energy*(energy_base + energy_per_cpu*cpu)
              + mobility_stability*S_h - delay*D_h - packet_loss*L_h + recovery_reuse*R_h
              + backup_redundancy*B_h - overload*Delta_h         (clipped to +-reward.clip)

    with S_h = min(1, LET_h / remaining), D_h = processing + route delay, L_h = route loss,
    R_h = recently recovered, B_h = min(1, neighbours / backup_target) and Delta_h the
    CPU+storage shortfall. Refusing costs A_reject = -false_reject for a new request and
    -handoff_drop*(0.35 + 0.65*q) for a handoff. The bias is

        b = clip((A_reject - max_h A_h) / temperature, -clip, +clip)

    positive when refusing beats the best placement (large overload), negative otherwise.
    Terms the policy cannot observe (topology re-formation, migration count, queue backlog,
    SLA and energy) are left out. No trainable parameters.
    """

    def __init__(self, cfg):
        super().__init__()
        w, e = cfg.reward, cfg.env
        self.w = {k: float(getattr(w, k)) for k in (
            "accept", "priority_bonus", "delay", "energy", "mobility_stability", "degraded_resilience",
            "recovery_reuse", "handoff_success", "restore_speed", "restore_tau", "backup_redundancy",
            "backup_target", "overload", "false_reject", "handoff_drop", "clip")}
        self.w["packet_loss"] = (float(getattr(w, "packet_loss", 0.0))
                                 if str(cfg.topology.radio_model) == "log_distance" else 0.0)
        self.energy_base, self.energy_per_cpu = float(e.energy_base), float(e.energy_per_cpu)
        self.max_neighbors = float(cfg.topology.max_neighbors)
        self.dt = float(cfg.mobility.time_step_s)
        m = cfg.model
        self.temperature = float(getattr(m, "admission_temperature", 1.0))
        self.clip = float(getattr(m, "admission_clip", 3.0))

    def host_values(self, obs):
        """A_h for every host [batch, hosts] and A_reject [batch], float64."""
        w = self.w
        f = obs["clpp_features"].to(torch.float64)
        s = obs["service_features"].to(torch.float64)
        x = obs["node_features"].to(torch.float64)
        q, cpu, ho = s[:, 5], s[:, 0], (s[:, 7] > 0.5).to(torch.float64)
        remaining = (30.0 * s[:, 11]).clamp_min(1.0)
        outage = 10.0 * s[:, 12]
        degraded = (x[..., 4] <= 0.0).any(-1).to(torch.float64)      # a failed host has reliability 0
        const = (w["accept"] + w["priority_bonus"] * q + w["degraded_resilience"] * degraded
                 + ho * (w["handoff_success"] + w["restore_speed"] * torch.exp(-outage / max(w["restore_tau"], 1e-6)))
                 - w["energy"] * (self.energy_base + self.energy_per_cpu * cpu))
        let_s = 60.0 * f[..., 5]                                       # LET_HORIZON = 60 s
        stab = (let_s / (remaining * self.dt).unsqueeze(-1)).clamp(0.0, 1.0)
        delay = f[..., 6] + f[..., 7]
        backup = (self.max_neighbors * f[..., 4] / max(w["backup_target"], 1.0)).clamp(0.0, 1.0)
        recovered = (x[..., 9] > 0.0).to(torch.float64)
        a = (const.unsqueeze(-1) + w["mobility_stability"] * stab - w["delay"] * delay
             - w["packet_loss"] * f[..., 9] + w["recovery_reuse"] * recovered
             + w["backup_redundancy"] * backup - w["overload"] * f[..., 8]).clamp(-w["clip"], w["clip"])
        a_reject = torch.where(ho > 0.5, -w["handoff_drop"] * (0.35 + 0.65 * q),
                               torch.full_like(q, -w["false_reject"]))
        return a, a_reject

    def forward(self, obs):
        a, a_reject = self.host_values(obs)
        n = a.shape[-1]
        valid = obs["action_mask"][:, :n] > 0.5
        best = a.masked_fill(~valid, -float("inf")).amax(-1)
        bias = ((a_reject - best) / max(self.temperature, 1e-6)).clamp(-self.clip, self.clip)
        return torch.where(valid.any(-1), bias, torch.zeros_like(bias))   # nothing feasible: no bias


class CLPPActorBackbone(PolicyBackbone):
    def __init__(self, cfg, node_dim, service_dim, edge_dim, spec):
        # 30 Sep 2026: the whole MAGARL family (the proposed row and its variants) uses the
        # CLPP actor; the 25 Sep package allowed it only on the proposed row.
        if not (spec.algo == 'dsac' and spec.prior_mode == 'clpp'):
            raise ValueError("Internal CLPP is reserved for the MAGARL DSAC actors")
        super().__init__(cfg, node_dim, service_dim, edge_dim, spec)
        self.clpp = CrossLayerPolicyPrior()
        self.admission = AdmissionPrior(cfg) if getattr(spec, "admission", False) else None
        self.admission_weight = float(getattr(cfg.model, "admission_weight", 1.0))

    def logits(self, obs, history=None):
        node_emb, graph_emb = self.encode(obs, history)
        logits = self.actor(graph_emb, node_emb)
        if 'clpp_features' not in obs:
            raise ValueError("MAGARL requires explicit CLPP measurements")
        if float(self.spec.prior_weight) != 0.0:
            prior = self.clpp(obs['clpp_features'], obs['action_mask']).to(logits.dtype)
            logits = logits + float(self.spec.prior_weight) * prior
        if self.admission is not None:                     # E2: bias on the reject logit only
            bias = self.admission(obs).to(logits.dtype)
            logits = torch.cat([logits[..., :-1], logits[..., -1:] + self.admission_weight * bias.unsqueeze(-1)], -1)
        return apply_action_mask(logits, obs.get('action_mask')) if self.spec.masking else logits
