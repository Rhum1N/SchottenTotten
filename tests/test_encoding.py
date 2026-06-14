"""Unit tests for training/encoding.py — observation vectorizer."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.cards import N_COLORS
from schotten_totten.game.observation import observe
from schotten_totten.game.rules import legal_action_mask, step
from schotten_totten.game.state import GameState
from schotten_totten.training.encoding import (
    CARD_DIM,
    OBS_DIM,
    _encode_cards,
    obs_to_vector,
)


def _new() -> GameState:
    return GameState.new_game(seed=0)


# ---------------------------------------------------------------------------
# card encoding
# ---------------------------------------------------------------------------

def test_card_dim():
    assert CARD_DIM == 15


def test_encode_single_card():
    # color 2, value 5
    enc = _encode_cards(np.array([[2, 5]], dtype=np.int8))
    assert enc.shape == (CARD_DIM,)
    assert enc[2] == 1.0                       # color one-hot
    assert enc[N_COLORS + (5 - 1)] == 1.0      # value one-hot
    assert enc.sum() == 2.0                    # exactly two hot bits


def test_encode_empty_card_is_zero():
    enc = _encode_cards(np.array([[-1, -1]], dtype=np.int8))
    assert np.array_equal(enc, np.zeros(CARD_DIM, dtype=np.float32))


def test_encode_multiple_cards_flattens():
    enc = _encode_cards(np.array([[0, 1], [5, 9]], dtype=np.int8))
    assert enc.shape == (2 * CARD_DIM,)
    # first card: color 0, value 1
    assert enc[0] == 1.0 and enc[N_COLORS + 0] == 1.0
    # second card: color 5, value 9
    assert enc[CARD_DIM + 5] == 1.0 and enc[CARD_DIM + N_COLORS + 8] == 1.0


# ---------------------------------------------------------------------------
# full vector
# ---------------------------------------------------------------------------

def test_vector_shape_and_dtype():
    obs = observe(_new(), 0)
    vec = obs_to_vector(obs)
    assert vec.shape == (OBS_DIM,)
    assert vec.dtype == np.float32


def test_vector_in_unit_range():
    obs = observe(_new(), 0)
    vec = obs_to_vector(obs)
    assert vec.min() >= 0.0
    assert vec.max() <= 1.0


def test_vector_shape_stable_mid_game():
    s = _new()
    rng = np.random.default_rng(1)
    for _ in range(8):
        legal = np.flatnonzero(legal_action_mask(s))
        step(s, int(rng.choice(legal)))
    for p in (0, 1):
        vec = obs_to_vector(observe(s, p))
        assert vec.shape == (OBS_DIM,)
        assert vec.min() >= 0.0 and vec.max() <= 1.0


def test_own_hand_encoded_at_front():
    obs = observe(_new(), 0)
    vec = obs_to_vector(obs)
    expected = _encode_cards(obs.own_hand)
    assert np.array_equal(vec[: len(expected)], expected)


def test_player_relative_seat_scalar():
    # observe() is only ever called on the current player's own turn, so the
    # seat scalar (third-from-last) reflects whose turn it is.
    s = _new()
    vec0 = obs_to_vector(observe(s, 0))
    assert vec0[-2] == 0.0
    # advance one ply so it becomes player 1's turn, then view as player 1
    legal = np.flatnonzero(legal_action_mask(s))
    step(s, int(legal[0]))
    vec1 = obs_to_vector(observe(s, 1))
    assert vec1[-2] == 1.0


def test_claimed_one_hot_relative():
    s = _new()
    s.claimed[0] = 0  # stone 0 claimed by player 0
    s.claimed[1] = 1  # stone 1 claimed by player 1
    # from player 0's view: stone 0 is "mine", stone 1 is "opp"
    vec = obs_to_vector(observe(s, 0))
    # claimed block: free(9), mine(9), opp(9), then 4 scalars at the end
    base = OBS_DIM - 4 - 3 * 9
    free, mine, opp = base, base + 9, base + 18
    assert vec[mine + 0] == 1.0      # stone 0 mine
    assert vec[opp + 1] == 1.0       # stone 1 opp
    assert vec[free + 2] == 1.0      # stone 2 still free
