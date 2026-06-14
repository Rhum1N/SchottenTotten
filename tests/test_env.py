"""Unit tests for training/env.py — the Gymnasium wrapper."""
from __future__ import annotations

import numpy as np
import pytest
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


# ---------------------------------------------------------------------------
# reward modes
# ---------------------------------------------------------------------------

def test_invalid_reward_mode_raises():
    with pytest.raises(ValueError):
        SchottenTottenEnv(opponent=RandomAgent(seed=0), reward_mode="bogus")


def test_claims_mode_rewards_are_nonneg_and_total_equals_stones_claimed():
    env = SchottenTottenEnv(opponent=RandomAgent(seed=0), reward_mode="claims")
    rng = np.random.default_rng(0)
    for ep_seed in range(8):
        env.reset(seed=ep_seed)
        terminated = False
        total = 0.0
        while not terminated:
            legal = np.flatnonzero(env.action_masks())
            _, reward, terminated, _, _ = env.step(int(rng.choice(legal)))
            assert reward >= 0.0  # claims are monotonic
            total += reward
        # total claim reward equals the number of stones the learner ended up owning
        learner_stones = int((env.state.claimed == env.learner_seat).sum())
        assert total == float(learner_stones)


def test_claims_mode_can_give_midgame_reward():
    # Unlike sparse, claims mode can return a positive reward before terminal.
    env = SchottenTottenEnv(opponent=RandomAgent(seed=0), reward_mode="claims")
    rng = np.random.default_rng(1)
    saw_positive_nonterminal = False
    for ep_seed in range(30):
        env.reset(seed=ep_seed)
        terminated = False
        while not terminated:
            legal = np.flatnonzero(env.action_masks())
            _, reward, terminated, _, _ = env.step(int(rng.choice(legal)))
            if reward > 0.0 and not terminated:
                saw_positive_nonterminal = True
                break
        if saw_positive_nonterminal:
            break
    assert saw_positive_nonterminal
