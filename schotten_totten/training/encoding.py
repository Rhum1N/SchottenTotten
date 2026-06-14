"""Flatten an Observation into a fixed-length float vector for a policy net.

Everything is encoded from the *current player's* perspective so a single policy
works from either seat: "my side" of each stone comes before the opponent's, and
`claimed` is one-hot over {unclaimed, mine, opponent's} rather than absolute
player ids. Cards use separate one-hots for color and value (color is categorical,
not ordinal). Empty card slots map to all-zeros.
"""
from __future__ import annotations

import numpy as np

from ..game.cards import (
    FORMATION_SIZE,
    HAND_SIZE,
    N_CARDS,
    N_COLORS,
    N_STONES,
    N_VALUES,
)
from ..game.observation import Observation

# One card -> color one-hot (N_COLORS) ++ value one-hot (N_VALUES).
CARD_DIM = N_COLORS + N_VALUES  # 15

# Turn counts are divided by this to land in [0, 1]. A game ends well under 100
# plies (at most ~54 cards are ever played, plus a few skips), so this never
# clips in practice; it just keeps the input stationary and bounded.
_TURN_NORM = 100.0

# Layout, in concatenation order:
#   own hand                 HAND_SIZE * CARD_DIM
#   my board   (all stones)  N_STONES * FORMATION_SIZE * CARD_DIM
#   opp board  (all stones)  N_STONES * FORMATION_SIZE * CARD_DIM
#   stone_fill mine, opp     2 * N_STONES
#   completed_at mine, opp   2 * N_STONES
#   claimed {free, mine, opp} 3 * N_STONES
#   scalars: opp_hand_size, deck_size, seat, turn   4
OBS_DIM = (
    HAND_SIZE * CARD_DIM
    + 2 * N_STONES * FORMATION_SIZE * CARD_DIM
    + 2 * N_STONES  # stone_fill
    + 2 * N_STONES  # completed_at
    + 3 * N_STONES  # claimed one-hot
    + 4             # scalars
)


def _encode_cards(cards: np.ndarray) -> np.ndarray:
    """(n, 2) int cards -> (n * CARD_DIM,) float32. Empty slots (-1) -> zeros."""
    cards = cards.reshape(-1, 2)
    n = len(cards)
    out = np.zeros((n, CARD_DIM), dtype=np.float32)
    valid = cards[:, 0] >= 0
    idx = np.flatnonzero(valid)
    out[idx, cards[valid, 0]] = 1.0                       # color one-hot
    out[idx, N_COLORS + (cards[valid, 1] - 1)] = 1.0      # value one-hot (1..9 -> 0..8)
    return out.ravel()


def obs_to_vector(obs: Observation) -> np.ndarray:
    """Project an Observation to a fixed (OBS_DIM,) float32 vector in [0, 1]."""
    p = obs.current_player
    opp = 1 - p

    fill = obs.stone_fill.astype(np.float32) / FORMATION_SIZE
    comp = obs.completed_at.astype(np.float32)
    comp = np.where(comp < 0, 0.0, (comp + 1.0) / _TURN_NORM)
    claimed = obs.claimed

    parts = [
        _encode_cards(obs.own_hand),
        _encode_cards(obs.stones[:, p]),
        _encode_cards(obs.stones[:, opp]),
        fill[:, p],
        fill[:, opp],
        comp[:, p].astype(np.float32),
        comp[:, opp].astype(np.float32),
        (claimed == -1).astype(np.float32),
        (claimed == p).astype(np.float32),
        (claimed == opp).astype(np.float32),
        np.array(
            [
                obs.opp_hand_size / HAND_SIZE,
                obs.deck_size / N_CARDS,
                float(p),
                min(obs.turn / _TURN_NORM, 1.0),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(parts)
