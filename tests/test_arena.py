"""Tests for arena/runner.py."""
from __future__ import annotations

from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.arena.runner import play_game


def test_play_game_returns_valid_winner():
    result = play_game(RandomAgent(seed=0), RandomAgent(seed=1), seed=0)
    assert result in (0, 1)


def test_play_game_deterministic():
    r1 = play_game(RandomAgent(seed=0), RandomAgent(seed=1), seed=42)
    r2 = play_game(RandomAgent(seed=0), RandomAgent(seed=1), seed=42)
    assert r1 == r2


def test_play_game_multiple_seeds():
    for seed in range(20):
        result = play_game(RandomAgent(seed=seed), RandomAgent(seed=seed + 1), seed=seed)
        assert result in (0, 1)
