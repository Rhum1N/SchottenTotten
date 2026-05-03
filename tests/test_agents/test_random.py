"""Tests for RandomAgent."""
from __future__ import annotations

import numpy as np

from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.game.observation import observe
from schotten_totten.game.rules import legal_action_mask
from schotten_totten.game.state import GameState


def _obs_and_mask(seed: int = 0):
    state = GameState.new_game(seed=seed)
    mask = legal_action_mask(state)
    obs = observe(state, state.current_player)
    return obs, mask


def test_act_returns_legal_action():
    obs, mask = _obs_and_mask()
    agent = RandomAgent(seed=0)
    action = agent.act(obs, mask)
    assert mask[action]


def test_act_reproducible_with_seed():
    obs, mask = _obs_and_mask()
    a1 = RandomAgent(seed=7).act(obs, mask)
    a2 = RandomAgent(seed=7).act(obs, mask)
    assert a1 == a2


def test_act_varies_across_seeds():
    obs, mask = _obs_and_mask()
    actions = {RandomAgent(seed=i).act(obs, mask) for i in range(20)}
    assert len(actions) > 1


def test_act_no_seed_does_not_crash():
    obs, mask = _obs_and_mask()
    RandomAgent().act(obs, mask)
