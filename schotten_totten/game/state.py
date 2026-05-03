"""Mutable, numpy-backed game state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .cards import (
    FORMATION_SIZE,
    HAND_SIZE,
    N_CARDS,
    N_PLAYERS,
    N_STONES,
    card_repr,
    make_deck,
)


@dataclass
class GameState:
    """Full ground-truth game state. Mutable; clone() before search/rollouts.

    Array shapes:
        stones        (N_STONES, N_PLAYERS, FORMATION_SIZE, 2) int8 — (color, value), empty = (-1,-1)
        stone_fill    (N_STONES, N_PLAYERS) int8                  — number of cards placed (0..3)
        completed_at  (N_STONES, N_PLAYERS) int16                 — turn at which side reached 3 cards; -1 if not
        hands         (N_PLAYERS, HAND_SIZE, 2) int8              — fixed slots; empty = (-1,-1)
        deck          (N_CARDS, 2) int8                           — pre-shuffled
        deck_ptr      int                                         — index of next card to draw
        claimed       (N_STONES,) int8                            — -1 unclaimed, else owning player
        current_player int                                        — 0 or 1
        turn          int                                         — turn counter, increments each ply

    The RNG is stored so all stochastic choices (initial shuffle, future agents) share one source.
    """

    stones: np.ndarray
    stone_fill: np.ndarray
    completed_at: np.ndarray
    hands: np.ndarray
    deck: np.ndarray
    deck_ptr: int
    claimed: np.ndarray
    current_player: int
    turn: int
    rng: np.random.Generator

    @classmethod
    def new_game(cls, seed: Optional[int] = None) -> "GameState":
        """Build a fresh state: shuffle the deck, deal HAND_SIZE cards to each player."""
        rng = np.random.default_rng(seed)
        deck = make_deck(rng)

        hands = np.full((N_PLAYERS, HAND_SIZE, 2), -1, dtype=np.int8)
        hands[0] = deck[:HAND_SIZE]
        hands[1] = deck[HAND_SIZE : 2 * HAND_SIZE]
        deck_ptr = N_PLAYERS * HAND_SIZE

        return cls(
            stones=np.full((N_STONES, N_PLAYERS, FORMATION_SIZE, 2), -1, dtype=np.int8),
            stone_fill=np.zeros((N_STONES, N_PLAYERS), dtype=np.int8),
            completed_at=np.full((N_STONES, N_PLAYERS), -1, dtype=np.int16),
            hands=hands,
            deck=deck,
            deck_ptr=deck_ptr,
            claimed=np.full((N_STONES,), -1, dtype=np.int8),
            current_player=0,
            turn=0,
            rng=rng,
        )

    def clone(self) -> "GameState":
        """Deep copy of all arrays. RNG is shared (callers can re-seed if they want)."""
        return GameState(
            stones=np.copy(self.stones),
            stone_fill=np.copy(self.stone_fill),
            completed_at=np.copy(self.completed_at),
            hands=np.copy(self.hands),
            deck=np.copy(self.deck),
            deck_ptr=self.deck_ptr,
            claimed=np.copy(self.claimed),
            current_player=self.current_player,
            turn=self.turn,
            rng=self.rng,
        )

    def __repr__(self) -> str:
        """Human-readable board view for debugging. Shows everything (no info hiding)."""
        claimed_str = " ".join(
            str(int(c)) if c >= 0 else "." for c in self.claimed
        )
        lines = [
            f"turn={self.turn} player={self.current_player} "
            f"deck={N_CARDS - self.deck_ptr} "
            f"claimed=[{claimed_str}]"
        ]
        for s in range(N_STONES):
            p1 = " ".join(card_repr(self.stones[s, 1, k]) for k in range(FORMATION_SIZE))
            p0 = " ".join(card_repr(self.stones[s, 0, k]) for k in range(FORMATION_SIZE))
            mark = "*" if self.claimed[s] >= 0 else " "
            lines.append(f"S{s}{mark} P1: {p1}  | P0: {p0}")
        for p in range(N_PLAYERS):
            h = " ".join(card_repr(self.hands[p, k]) for k in range(HAND_SIZE))
            lines.append(f"hand P{p}: {h}")
        return "\n".join(lines)
