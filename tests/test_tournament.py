"""Unit tests for arena/tournament.py — head-to-head stats."""
from __future__ import annotations

import numpy as np

from schotten_totten.agents.heuristic import HeuristicAgent
from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.arena.tournament import format_matrix, play_match, round_robin


def test_play_match_rate_in_range():
    rate = play_match(RandomAgent(seed=0), RandomAgent(seed=1), n_games=20, seed=0)
    assert 0.0 <= rate <= 1.0


def test_play_match_reproducible():
    a = play_match(HeuristicAgent(), RandomAgent(seed=0), n_games=20, seed=7)
    b = play_match(HeuristicAgent(), RandomAgent(seed=0), n_games=20, seed=7)
    assert a == b


def test_heuristic_beats_random():
    # The harness should reflect real strength: the heuristic should win most
    # games against a uniform-random agent.
    rate = play_match(HeuristicAgent(), RandomAgent(seed=0), n_games=40, seed=0)
    assert rate > 0.6


def test_round_robin_shape_and_diagonal():
    agents = {
        "rand": RandomAgent(seed=0),
        "heur": HeuristicAgent(),
    }
    names, matrix = round_robin(agents, n_games=10, seed=0)
    assert names == ["rand", "heur"]
    assert matrix.shape == (2, 2)
    assert np.isnan(matrix[0, 0]) and np.isnan(matrix[1, 1])
    assert 0.0 <= matrix[0, 1] <= 1.0
    assert 0.0 <= matrix[1, 0] <= 1.0


def test_format_matrix_mentions_names():
    agents = {"rand": RandomAgent(seed=0), "heur": HeuristicAgent()}
    names, matrix = round_robin(agents, n_games=6, seed=0)
    text = format_matrix(names, matrix)
    assert "rand" in text and "heur" in text
