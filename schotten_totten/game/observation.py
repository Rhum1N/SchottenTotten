"""Per-player view of the state. Hides the opponent's hand and deck order."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .state import GameState


@dataclass
class Observation:
    """Public + own-private information visible to a single player.

    Array shapes mirror GameState, except:
        own_hand          (HAND_SIZE, 2) int8 — this player's hand
        opp_hand_size     int                  — number of cards opponent holds (public)
        deck_size         int                  — cards remaining in the deck (public)
        stones, stone_fill, completed_at, claimed — same as GameState (all public)
        current_player, turn — same as GameState
    """

    own_hand: np.ndarray
    opp_hand_size: int
    deck_size: int
    stones: np.ndarray
    stone_fill: np.ndarray
    completed_at: np.ndarray
    claimed: np.ndarray
    current_player: int
    turn: int


def observe(state: GameState, player: int) -> Observation:
    """Project the full state to the information set visible to `player`."""
    opp = 1 - player
    opp_hand = state.hands[opp]
    opp_hand_size = int((opp_hand[:, 0] != -1).sum())
    deck_size = int(state.deck.shape[0] - state.deck_ptr)

    return Observation(
        own_hand=state.hands[player].copy(),
        opp_hand_size=opp_hand_size,
        deck_size=deck_size,
        stones=state.stones.copy(),
        stone_fill=state.stone_fill.copy(),
        completed_at=state.completed_at.copy(),
        claimed=state.claimed.copy(),
        current_player=state.current_player,
        turn=state.turn,
    )
