"""MAGARL-only measurements; state transitions and rewards are those of the base environment."""
import numpy as np
from .iot_env import EpisodeIoTEnv, LET_HORIZON


class CLPPObservationEnv(EpisodeIoTEnv):
    def clpp_features(self):
        req = self.request
        loss = (1.0 - np.clip(self.path_success, 0.0, 1.0)
                if self.topology.radio_model == "log_distance" else np.zeros(self.n))
        return np.stack([
            self.cpu, self.storage, self.reliability, self.energy,
            np.clip(self.degree / max(1.0, float(self.cfg.topology.max_neighbors)), 0.0, 1.0),
            np.clip(self.path_let / LET_HORIZON, 0.0, 1.0), self.proc_delay,
            np.where(np.isfinite(self.path_latency), self.path_latency, 1.0),
            np.maximum(0.0, req.cpu - self.cpu) + np.maximum(0.0, req.storage - self.storage),
            loss,
        ], axis=-1).astype(np.float64, copy=True)

    def _obs(self):
        obs = super()._obs()
        obs["clpp_features"] = self.clpp_features()
        return obs

    def _observe(self):
        obs = super()._observe()
        # Match the original fresh-mask/fresh-prior contract when graph state lags.
        if self._delay > 0 and not self._delay_mask:
            obs["clpp_features"] = self.clpp_features()
        return obs
