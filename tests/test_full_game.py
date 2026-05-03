"""End-to-end test: two random agents play a full game to completion."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.rules import is_terminal, legal_action_mask, skip_turn, step, winner
from schotten_totten.game.state import GameState


def _play_random_game(seed: int) -> int:
    rng = np.random.default_rng(seed)
    state = GameState.new_game(seed=seed)
    while not is_terminal(state):
        legal = np.flatnonzero(legal_action_mask(state))
        if len(legal) == 0:
            skip_turn(state)
        else:
            step(state, int(rng.choice(legal)))
    return winner(state)


def test_game_terminates():
    result = _play_random_game(seed=0)
    assert result in (0, 1)


def test_game_terminates_different_seeds():
    for seed in range(20):
        result = _play_random_game(seed=seed)
        assert result in (0, 1)
