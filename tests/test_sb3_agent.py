"""Unit tests for agents/sb3_agent.py — the SB3 model -> Agent adapter."""
from __future__ import annotations

import numpy as np
import pytest

from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.agents.sb3_agent import SB3Agent
from schotten_totten.game.observation import observe
from schotten_totten.game.rules import (
    is_terminal,
    legal_action_mask,
    skip_turn,
    step,
)
from schotten_totten.game.state import GameState
from schotten_totten.training.encoding import OBS_DIM


class _FakeModel:
    """Records how predict was called and returns a fixed action."""

    def __init__(self, action: int) -> None:
        self.action = action
        self.last = None

    def predict(self, obs, action_masks=None, deterministic=False):
        self.last = {
            "obs_shape": obs.shape,
            "action_masks": action_masks,
            "deterministic": deterministic,
        }
        return np.int64(self.action), None


def test_adapter_vectorizes_and_passes_mask_through():
    model = _FakeModel(action=7)
    agent = SB3Agent(model, deterministic=True)

    s = GameState.new_game(seed=0)
    obs = observe(s, 0)
    mask = legal_action_mask(s)

    a = agent.act(obs, mask)

    assert a == 7
    assert isinstance(a, int)
    assert model.last["obs_shape"] == (OBS_DIM,)
    assert model.last["action_masks"] is mask
    assert model.last["deterministic"] is True


def test_deterministic_flag_defaults_true_and_is_configurable():
    s = GameState.new_game(seed=0)
    obs = observe(s, 0)
    mask = legal_action_mask(s)

    m1 = _FakeModel(0)
    SB3Agent(m1).act(obs, mask)
    assert m1.last["deterministic"] is True

    m2 = _FakeModel(0)
    SB3Agent(m2, deterministic=False).act(obs, mask)
    assert m2.last["deterministic"] is False


def test_real_model_only_picks_legal_actions():
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO

    from schotten_totten.training.env import SchottenTottenEnv

    env = SchottenTottenEnv(opponent=RandomAgent(seed=0))
    model = MaskablePPO("MlpPolicy", env, verbose=0)
    agent = SB3Agent(model)

    # Drive a full game with the (untrained) agent on both seats; every action
    # it returns must be legal, which only holds if the mask reaches the policy.
    s = GameState.new_game(seed=1)
    plies = 0
    while not is_terminal(s):
        mask = legal_action_mask(s)
        if not mask.any():
            skip_turn(s)
            continue
        a = agent.act(observe(s, s.current_player), mask)
        assert mask[a], f"agent picked illegal action {a}"
        step(s, a)
        plies += 1
        assert plies < 500
