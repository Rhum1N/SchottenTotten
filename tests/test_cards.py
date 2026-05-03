"""Unit tests for cards.py — deck construction and formation evaluation."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.cards import (
    BATTALION,
    HOST,
    N_CARDS,
    N_COLORS,
    N_VALUES,
    PHALANX,
    SKIRMISH,
    WEDGE,
    card_repr,
    formation_strength,
    make_deck,
)


def _f(*cards: tuple[int, int]) -> np.ndarray:
    """Build a (3, 2) int8 formation from (color, value) literals."""
    return np.array(cards, dtype=np.int8)


# --- formation_strength: type classification --------------------------------

def test_wedge():
    # same color, consecutive
    assert formation_strength(_f((0, 3), (0, 4), (0, 5))) == (WEDGE, 12)


def test_wedge_unsorted_input():
    assert formation_strength(_f((2, 7), (2, 5), (2, 6))) == (WEDGE, 18)


def test_phalanx():
    assert formation_strength(_f((0, 5), (1, 5), (2, 5))) == (PHALANX, 15)


def test_battalion():
    assert formation_strength(_f((0, 2), (0, 5), (0, 9))) == (BATTALION, 16)


def test_skirmish():
    assert formation_strength(_f((0, 3), (1, 4), (2, 5))) == (SKIRMISH, 12)


def test_host():
    assert formation_strength(_f((0, 2), (1, 5), (2, 9))) == (HOST, 16)


def test_skirmish_not_triggered_by_duplicates():
    # 5,5,6 is NOT a skirmish (consecutive needs distinct values)
    assert formation_strength(_f((0, 5), (1, 5), (2, 6))) == (HOST, 16)


def test_phalanx_beats_battalion_even_when_battalion_higher_sum():
    weak_phalanx = formation_strength(_f((0, 1), (1, 1), (2, 1)))     # (PHALANX, 3)
    strong_battalion = formation_strength(_f((0, 7), (0, 8), (0, 9))) # actually a wedge
    # Use a real battalion that isn't a wedge:
    strong_battalion = formation_strength(_f((0, 2), (0, 5), (0, 9))) # (BATTALION, 16)
    assert weak_phalanx > strong_battalion


# --- formation_strength: full ordering --------------------------------------

def test_type_ordering():
    host = formation_strength(_f((0, 2), (1, 5), (2, 9)))
    skirmish = formation_strength(_f((0, 3), (1, 4), (2, 5)))
    battalion = formation_strength(_f((0, 2), (0, 5), (0, 9)))
    phalanx = formation_strength(_f((0, 5), (1, 5), (2, 5)))
    wedge = formation_strength(_f((0, 3), (0, 4), (0, 5)))
    assert host < skirmish < battalion < phalanx < wedge


def test_sum_tiebreak_within_same_type():
    low = formation_strength(_f((0, 1), (0, 2), (0, 3)))   # WEDGE sum 6
    high = formation_strength(_f((0, 7), (0, 8), (0, 9)))  # WEDGE sum 24
    assert high > low


# --- make_deck --------------------------------------------------------------

def test_deck_shape_and_dtype():
    deck = make_deck(np.random.default_rng(0))
    assert deck.shape == (N_CARDS, 2)
    assert deck.dtype == np.int8


def test_deck_contains_each_card_exactly_once():
    deck = make_deck(np.random.default_rng(0))
    seen = {(int(c), int(v)) for c, v in deck}
    expected = {(c, v) for c in range(N_COLORS) for v in range(1, N_VALUES + 1)}
    assert seen == expected


def test_deck_shuffle_is_deterministic_given_seed():
    a = make_deck(np.random.default_rng(42))
    b = make_deck(np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_deck_shuffle_differs_across_seeds():
    a = make_deck(np.random.default_rng(0))
    b = make_deck(np.random.default_rng(1))
    assert not np.array_equal(a, b)


# --- card_repr --------------------------------------------------------------

def test_card_repr_normal():
    assert card_repr(np.array([0, 7], dtype=np.int8)) == "(R,7)"


def test_card_repr_empty():
    assert card_repr(np.array([-1, -1], dtype=np.int8)) == "__"
