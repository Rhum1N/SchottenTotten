"""Agent protocol. Any class with act(obs, legal_mask) -> int satisfies it."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from schotten_totten.game.observation import Observation


class Agent(Protocol):
    def act(self, obs: Observation, legal_mask: np.ndarray) -> int: ...
