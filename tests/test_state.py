"""Unit tests for state.py — new_game, clone, and __repr__."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.cards import (
    FORMATION_SIZE,
    HAND_SIZE,
    N_CARDS,
    N_PLAYERS,
    N_STONES,
)
from schotten_totten.game.state import GameState


# --- new_game ---------------------------------------------------------------

def test_new_game_shapes_and_dtypes():
    s = GameState.new_game(seed=0)
    assert s.stones.shape == (N_STONES, N_PLAYERS, FORMATION_SIZE, 2)
    assert s.stones.dtype == np.int8
    assert s.stone_fill.shape == (N_STONES, N_PLAYERS)
    assert s.completed_at.shape == (N_STONES, N_PLAYERS)
    assert s.completed_at.dtype == np.int16
    assert s.hands.shape == (N_PLAYERS, HAND_SIZE, 2)
    assert s.deck.shape == (N_CARDS, 2)
    assert s.claimed.shape == (N_STONES,)


def test_new_game_initial_counters():
    s = GameState.new_game(seed=0)
    assert s.current_player == 0
    assert s.turn == 0
    assert s.deck_ptr == N_PLAYERS * HAND_SIZE


def test_new_game_board_is_empty():
    s = GameState.new_game(seed=0)
    assert (s.stones == -1).all()
    assert (s.stone_fill == 0).all()
    assert (s.completed_at == -1).all()
    assert (s.claimed == -1).all()


def test_new_game_hands_are_dealt():
    s = GameState.new_game(seed=0)
    # No empty slots in hands at game start
    assert (s.hands != -1).all()


def test_new_game_is_deterministic_given_seed():
    a = GameState.new_game(seed=42)
    b = GameState.new_game(seed=42)
    assert np.array_equal(a.hands, b.hands)
    assert np.array_equal(a.deck, b.deck)


def test_new_game_differs_across_seeds():
    a = GameState.new_game(seed=0)
    b = GameState.new_game(seed=1)
    assert not np.array_equal(a.hands, b.hands)


# --- clone ------------------------------------------------------------------

def test_clone_arrays_are_independent():
    s = GameState.new_game(seed=0)
    c = s.clone()
    c.hands[0, 0] = [-1, -1]
    c.claimed[0] = 1
    assert not np.array_equal(s.hands, c.hands)
    assert s.claimed[0] == -1


def test_clone_preserves_values():
    s = GameState.new_game(seed=0)
    c = s.clone()
    assert np.array_equal(s.hands, c.hands)
    assert np.array_equal(s.deck, c.deck)
    assert c.deck_ptr == s.deck_ptr
    assert c.current_player == s.current_player
    assert c.turn == s.turn


# --- __repr__ ---------------------------------------------------------------

def test_repr_runs_and_mentions_key_fields():
    s = GameState.new_game(seed=0)
    r = repr(s)
    assert "turn=0" in r
    assert "player=0" in r
    assert "S0" in r and "S8" in r
    assert "hand P0" in r and "hand P1" in r
