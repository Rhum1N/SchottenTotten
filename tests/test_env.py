"""Unit tests for training/env.py — the Gymnasium wrapper."""
from __future__ import annotations

import numpy as np
from gymnasium.utils.env_checker import check_env

from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.game.rules import N_ACTIONS
from schotten_totten.training.encoding import OBS_DIM
from schotten_totten.training.env import SchottenTottenEnv


def _env() -> SchottenTottenEnv:
    return SchottenTottenEnv(opponent=RandomAgent(seed=0))


def test_spaces():
    env = _env()
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.action_space.n == N_ACTIONS


def test_passes_gymnasium_check():
    # check_env runs reset/step, validates spaces, dtypes, and the 5-tuple API.
    check_env(_env(), skip_render_check=True)


def test_reset_returns_valid_obs():
    env = _env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_action_mask_nonempty_on_reset():
    env = _env()
    env.reset(seed=0)
    mask = env.action_masks()
    assert mask.shape == (N_ACTIONS,)
    assert mask.any()  # learner always has a legal move when control returns


def test_random_rollout_terminates_with_zero_sum_reward():
    env = _env()
    rng = np.random.default_rng(3)
    for ep_seed in range(10):
        env.reset(seed=ep_seed)
        terminated = False
        final_reward = None
        steps = 0
        while not terminated:
            legal = np.flatnonzero(env.action_masks())
            obs, reward, terminated, truncated, info = env.step(int(rng.choice(legal)))
            final_reward = reward
            steps += 1
            assert steps < 500  # guard against a stuck game
        assert final_reward in (-1.0, 1.0)


def test_reward_zero_before_terminal():
    env = _env()
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    legal = np.flatnonzero(env.action_masks())
    obs, reward, terminated, truncated, info = env.step(int(rng.choice(legal)))
    if not terminated:
        assert reward == 0.0


def test_seat_randomization_varies():
    env = _env()
    seats = set()
    for s in range(20):
        env.reset(seed=s)
        seats.add(env.learner_seat)
    assert seats == {0, 1}
