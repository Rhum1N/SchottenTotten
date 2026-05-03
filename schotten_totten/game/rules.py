"""Pure-function rules engine. All functions take a GameState; step() mutates it."""
from __future__ import annotations

import numpy as np

from .cards import FORMATION_SIZE, HAND_SIZE, N_STONES
from .state import GameState

# Action encoding: a single int in [0, N_STONES * HAND_SIZE).
#   action = stone_idx * HAND_SIZE + hand_slot
# Stone-major layout so a fixed stone is a contiguous slice — friendly to a
# (N_STONES, HAND_SIZE) policy head and to "mask out one stone" operations.
N_ACTIONS = N_STONES * HAND_SIZE


def encode_action(stone_idx: int, hand_slot: int) -> int:
    return stone_idx * HAND_SIZE + hand_slot


def decode_action(action: int) -> tuple[int, int]:
    """Return (stone_idx, hand_slot)."""
    stone_idx, hand_slot = divmod(action, HAND_SIZE)
    return stone_idx, hand_slot


def legal_action_mask(state: GameState) -> np.ndarray:
    """Boolean mask of shape (N_ACTIONS,). True where the current player may play.

    An action (stone_idx, hand_slot) is legal iff:
      * the stone is unclaimed,
      * the current player's side of that stone has a free slot,
      * the hand slot holds a card (not the empty sentinel).
    """
    p = state.current_player
    stone_ok = (state.claimed == -1) & (state.stone_fill[:, p] < FORMATION_SIZE)  # (N_STONES,)
    hand_ok = state.hands[p, :, 0] != -1                                          # (HAND_SIZE,)
    return (stone_ok[:, None] & hand_ok[None, :]).ravel()


def step(state: GameState, action: int) -> None:
    """Apply an action in place: place card → auto-claim → draw → swap player.

    Raises ValueError if the action is illegal.
    """
    ...


def can_claim(state: GameState, stone_idx: int, player: int) -> bool:
    """Brute-force claim check: is `player`'s side at `stone_idx` provably best?

    Enumerates every 3-card formation the opponent could still form using
    (deck remainder) ∪ (opponent hand) ∪ (cards already on opponent's side of this stone).
    Returns True iff our completed formation strictly beats the opponent's best possible.

    Notes:
        * Brute force for correctness; ~O(C(pool, k)) with pool <= ~50, k <= 3.
        * TODO: optimize by checking formation types top-down against the candidate pool.
          Expected speedup: ~100x. Matters once self-play RL is running.
    """
    ...


def auto_claim(state: GameState) -> None:
    """Claim every stone the current player can legally claim, in stone-index order."""
    ...


def is_terminal(state: GameState) -> bool:
    """True iff some player has 5 stones total or 3 adjacent stones."""
    ...


def winner(state: GameState) -> int:
    """Return 0 or 1 if the game is over with a winner, else -1."""
    ...
