"""Card encoding, deck construction, and formation evaluation."""
from __future__ import annotations

import numpy as np

# --- Game constants ---------------------------------------------------------
N_COLORS = 6
N_VALUES = 9
N_CARDS = N_COLORS * N_VALUES        # 54
HAND_SIZE = 6
N_STONES = 9
FORMATION_SIZE = 3
N_PLAYERS = 2

# Formation types, ordered so a higher int beats a lower int.
HOST = 0          # "Somme" — anything else
SKIRMISH = 1      # "Suite" — 3 consecutive values, mixed colors
BATTALION = 2     # "Couleur" — 3 same color
PHALANX = 3       # "Brelan" — 3 same value
WEDGE = 4         # "Suite couleur" — same color AND consecutive values

# Sentinel for an empty card slot.
EMPTY_CARD = np.array([-1, -1], dtype=np.int8)

# Single-letter color tags for pretty-printing. Index = color id.
_COLOR_TAGS = "ROYGBP"  # Red, Orange, Yellow, Green, Blue, Purple


def make_deck(rng: np.random.Generator) -> np.ndarray:
    """Return a shuffled deck of shape (N_CARDS, 2) with dtype int8.

    Each row is (color, value) with color in [0, N_COLORS) and value in [1, N_VALUES].
    """
    colors = np.repeat(np.arange(N_COLORS, dtype=np.int8), N_VALUES)
    values = np.tile(np.arange(1, N_VALUES + 1, dtype=np.int8), N_COLORS)
    deck = np.stack([colors, values], axis=1)
    perm = rng.permutation(N_CARDS)
    return deck[perm]


def formation_strength(cards: np.ndarray) -> tuple[int, int]:
    """Evaluate a complete 3-card formation.

    Args:
        cards: int8 array of shape (FORMATION_SIZE, 2).
    Returns:
        (formation_type, sum_of_values). Tuples compare lexicographically:
        higher type wins, ties broken by higher sum.
    """
    colors = cards[:, 0]
    values = cards[:, 1]
    total = int(values.sum())

    same_color = bool(np.all(colors == colors[0]))
    same_value = bool(np.all(values == values[0]))
    sv = np.sort(values)
    consecutive = bool(sv[1] == sv[0] + 1 and sv[2] == sv[1] + 1)

    if same_color and consecutive:
        return (WEDGE, total)
    if same_value:
        return (PHALANX, total)
    if same_color:
        return (BATTALION, total)
    if consecutive:
        return (SKIRMISH, total)
    return (HOST, total)


def card_repr(card: np.ndarray) -> str:
    """Pretty-print a single card, e.g. '(R,7)' or '__' for empty."""
    c, v = int(card[0]), int(card[1])
    if c < 0:
        return "__"
    return f"({_COLOR_TAGS[c]},{v})"
