"""Unit tests for observation.py — per-player state projection."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.cards import HAND_SIZE, N_CARDS, N_STONES
from schotten_totten.game.observation import observe
from schotten_totten.game.state import GameState


def _new() -> GameState:
    return GameState.new_game(seed=0)


# ---------------------------------------------------------------------------
# own_hand / opp_hand_size
# ---------------------------------------------------------------------------

def test_own_hand_matches_state():
    s = _new()
    obs = observe(s, 0)
    assert np.array_equal(obs.own_hand, s.hands[0])


def test_own_hand_is_copy():
    s = _new()
    obs = observe(s, 0)
    obs.own_hand[0] = (-1, -1)
    # mutation should not propagate back
    assert s.hands[0, 0, 0] != -1


def test_opp_hand_size_full_hand():
    s = _new()
    obs = observe(s, 0)
    expected = int((s.hands[1, :, 0] != -1).sum())
    assert obs.opp_hand_size == expected


def test_opp_hand_size_partial():
    s = _new()
    s.hands[1, 0] = (-1, -1)
    s.hands[1, 1] = (-1, -1)
    obs = observe(s, 0)
    assert obs.opp_hand_size == HAND_SIZE - 2


def test_observe_player1_own_hand():
    s = _new()
    obs = observe(s, 1)
    assert np.array_equal(obs.own_hand, s.hands[1])


def test_observe_player1_opp_hand_size():
    s = _new()
    obs = observe(s, 1)
    expected = int((s.hands[0, :, 0] != -1).sum())
    assert obs.opp_hand_size == expected


# ---------------------------------------------------------------------------
# deck_size
# ---------------------------------------------------------------------------

def test_deck_size_at_start():
    s = _new()
    obs = observe(s, 0)
    assert obs.deck_size == N_CARDS - s.deck_ptr


def test_deck_size_after_advance():
    s = _new()
    s.deck_ptr += 5
    obs = observe(s, 0)
    assert obs.deck_size == N_CARDS - s.deck_ptr


def test_deck_size_empty():
    s = _new()
    s.deck_ptr = N_CARDS
    obs = observe(s, 0)
    assert obs.deck_size == 0


# ---------------------------------------------------------------------------
# public board fields are copies of state
# ---------------------------------------------------------------------------

def test_stones_match():
    s = _new()
    obs = observe(s, 0)
    assert np.array_equal(obs.stones, s.stones)


def test_stones_is_copy():
    s = _new()
    obs = observe(s, 0)
    original = int(s.stones[0, 0, 0, 0])
    obs.stones[0, 0, 0, 0] = 99
    assert s.stones[0, 0, 0, 0] == original


def test_stone_fill_matches():
    s = _new()
    obs = observe(s, 0)
    assert np.array_equal(obs.stone_fill, s.stone_fill)


def test_completed_at_matches():
    s = _new()
    obs = observe(s, 0)
    assert np.array_equal(obs.completed_at, s.completed_at)


def test_claimed_matches():
    s = _new()
    obs = observe(s, 0)
    assert np.array_equal(obs.claimed, s.claimed)


# ---------------------------------------------------------------------------
# scalar fields
# ---------------------------------------------------------------------------

def test_current_player_and_turn():
    s = _new()
    obs = observe(s, 0)
    assert obs.current_player == s.current_player
    assert obs.turn == s.turn
