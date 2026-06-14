"""Adapter: wrap a trained SB3 model as an Agent.

Bridges the two interfaces. The `Agent` protocol speaks `Observation` + legal
mask; an SB3 (Maskable) model speaks the flat obs vector + action-mask array.
With this adapter a trained policy plugs into the arena runner for evaluation
and serves as a frozen opponent inside `SchottenTottenEnv` for self-play.

Duck-types `model.predict(obs, action_masks=..., deterministic=...) -> (action, state)`,
so importing this module does not require stable-baselines3 to be installed.
"""
from __future__ import annotations

import numpy as np

from ..game.observation import Observation
from ..training.encoding import obs_to_vector


class SB3Agent:
    def __init__(self, model, deterministic: bool = True) -> None:
        self.model = model
        self.deterministic = deterministic

    def act(self, obs: Observation, legal_mask: np.ndarray) -> int:
        vec = obs_to_vector(obs)
        action, _ = self.model.predict(
            vec, action_masks=legal_mask, deterministic=self.deterministic
        )
        return int(action)
