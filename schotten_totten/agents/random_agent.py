"""Uniform-random agent: picks any legal action with equal probability."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.observation import Observation


class RandomAgent:
    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int) -> None:
        """Reset the RNG so an env can make episodes reproducible from its seed."""
        self.rng = np.random.default_rng(seed)

    def act(self, obs: Observation, legal_mask: np.ndarray) -> int:
        legal = np.flatnonzero(legal_mask)
        return int(self.rng.choice(legal))
