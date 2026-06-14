"""Single-agent Gymnasium env over the Schotten Totten engine.

The opponent lives inside the env: `step` applies the learner's move, then plays
the opponent's moves (and skips the learner when it has no legal move) until the
learner faces a real decision or the game ends. The opponent is any object with
the `Agent` protocol (`act(obs, mask) -> int`) and is swappable for self-play.

Reward is sparse and zero-sum from the learner's perspective: +1 win, -1 loss,
0 on every non-terminal step. The learner's seat is randomized each episode so a
single policy learns to play from either side (the encoding is seat-relative).

Action masking is exposed via `action_masks()` for sb3-contrib's MaskablePPO.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..agents.base import Agent
from ..game.observation import observe
from ..game.rules import (
    N_ACTIONS,
    is_terminal,
    legal_action_mask,
    skip_turn,
    step,
    winner,
)
from ..game.state import GameState
from .encoding import OBS_DIM, obs_to_vector


class SchottenTottenEnv(gym.Env):
    metadata = {"render_modes": []}

    REWARD_MODES = ("sparse", "claims")

    def __init__(self, opponent: Agent, reward_mode: str = "sparse") -> None:
        super().__init__()
        if reward_mode not in self.REWARD_MODES:
            raise ValueError(
                f"reward_mode {reward_mode!r} not in {self.REWARD_MODES}"
            )
        self.opponent = opponent
        self.reward_mode = reward_mode
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.state: GameState | None = None
        self.learner_seat: int = 0

    # -- gym API ------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(2**31 - 1))
        self.state = GameState.new_game(seed=game_seed)
        self.learner_seat = int(self.np_random.integers(2))
        # Drive the opponent's randomness from the env seed so episodes are
        # reproducible. Deterministic opponents (no reseed) are left alone.
        if hasattr(self.opponent, "reseed"):
            self.opponent.reseed(int(self.np_random.integers(2**31 - 1)))
        self._advance()
        return self._obs(), {}

    def step(self, action: int):
        claims_before = int((self.state.claimed == self.learner_seat).sum())
        step(self.state, int(action))   # learner's move; MaskablePPO keeps it legal
        self._advance()
        terminated = is_terminal(self.state)
        reward = self._reward(terminated, claims_before)
        return self._obs(), reward, terminated, False, {}

    def _reward(self, terminated: bool, claims_before: int) -> float:
        """Reward for the step just taken, from the learner's perspective.

        sparse: +1 win / -1 loss at terminal, 0 otherwise.
        claims: +1 per stone the learner newly claimed this step (dense). No
                explicit win/loss term — phase-2 sparse training supplies that.
                Claims are monotonic (you never lose a stone), so the delta is
                always >= 0 and counts only the learner's own claims.
        """
        if self.reward_mode == "claims":
            claims_after = int((self.state.claimed == self.learner_seat).sum())
            return float(claims_after - claims_before)
        if terminated:
            return 1.0 if winner(self.state) == self.learner_seat else -1.0
        return 0.0

    def action_masks(self) -> np.ndarray:
        """Legal-action mask at the current (learner's) decision point."""
        return legal_action_mask(self.state)

    # -- internals ----------------------------------------------------------

    def _advance(self) -> None:
        """Play forward until the learner has a legal decision, or the game ends.

        Opponent turns are played via its policy. If a player (either side) has
        no legal move, that turn is skipped — including the learner's, since the
        action space has no explicit pass.
        """
        while not is_terminal(self.state):
            p = self.state.current_player
            mask = legal_action_mask(self.state)
            if p == self.learner_seat:
                if mask.any():
                    return
                skip_turn(self.state)
                continue
            if not mask.any():
                skip_turn(self.state)
                continue
            obs = observe(self.state, p)
            action = self.opponent.act(obs, mask)
            step(self.state, action)

    def _obs(self) -> np.ndarray:
        return obs_to_vector(observe(self.state, self.learner_seat))
