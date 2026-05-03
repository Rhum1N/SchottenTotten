"""Pure-function rules engine. All functions take a GameState; step() mutates it."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .cards import FORMATION_SIZE, HAND_SIZE, N_CARDS, N_PLAYERS, N_STONES, formation_strength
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

    Order of effects, in case it ever matters: the played card is committed and
    `completed_at` stamped before `auto_claim` runs, and the draw happens after
    `auto_claim` so the to-be-drawn card is still in the opponent's candidate
    pool when claimability is checked. The turn counter increments at the end
    of the step (so `completed_at` records the turn during which the formation
    was completed).

    Raises ValueError if the action is illegal.
    """
    if not legal_action_mask(state)[action]:
        raise ValueError(f"illegal action {action} for current state")

    stone_idx, hand_slot = decode_action(action)
    p = state.current_player

    slot_to_fill = int(state.stone_fill[stone_idx, p])
    state.stones[stone_idx, p, slot_to_fill] = state.hands[p, hand_slot]
    state.stone_fill[stone_idx, p] = slot_to_fill + 1
    if slot_to_fill + 1 == FORMATION_SIZE:
        state.completed_at[stone_idx, p] = state.turn

    # Empty the hand slot. If the deck has cards, the draw below refills it.
    state.hands[p, hand_slot] = -1

    auto_claim(state)

    if state.deck_ptr < N_CARDS:
        state.hands[p, hand_slot] = state.deck[state.deck_ptr]
        state.deck_ptr += 1

    state.turn += 1
    state.current_player = 1 - p


def can_claim(state: GameState, stone_idx: int, player: int) -> bool:
    """Brute-force claim check: is `player`'s side at `stone_idx` provably best?

    Preconditions: the stone must be unclaimed and the player's side must be
    complete (3 cards). Returns False if either fails (so callers can ask freely).

    Opponent's hypothetical formation is built by taking the cards already on
    their side of this stone as fixed, and filling the remaining slots from
    (deck remainder) ∪ (opponent hand). We claim iff for every such completion
    our (type, sum) strictly beats theirs, with one wrinkle:
      * If the opponent's side is also complete, ties go to whoever completed
        first per `completed_at`.
      * If the opponent's side is incomplete, any tying completion would happen
        in the future (turn > our completed_at), so ties favor us automatically.

    Notes:
        * Brute force for correctness; ~O(C(pool, k)) with pool <= ~50, k <= 3.
        * TODO: optimize by checking formation types top-down against the candidate pool.
          Expected speedup: ~100x. Matters once self-play RL is running.
    """
    if state.claimed[stone_idx] != -1:
        return False
    if state.stone_fill[stone_idx, player] != FORMATION_SIZE:
        return False

    opp = 1 - player
    our_strength = formation_strength(state.stones[stone_idx, player])
    our_completed = int(state.completed_at[stone_idx, player])

    opp_fill = int(state.stone_fill[stone_idx, opp])

    # Opponent's side is also complete: their formation is fixed, just compare.
    if opp_fill == FORMATION_SIZE:
        opp_strength = formation_strength(state.stones[stone_idx, opp])
        if our_strength > opp_strength:
            return True
        if our_strength == opp_strength:
            opp_completed = int(state.completed_at[stone_idx, opp])
            return our_completed < opp_completed
        return False

    # Opponent's side is incomplete: enumerate all completions from the pool.
    fixed_cards = state.stones[stone_idx, opp, :opp_fill]  # (opp_fill, 2)
    needed = FORMATION_SIZE - opp_fill

    deck_remainder = state.deck[state.deck_ptr :]
    opp_hand = state.hands[opp]
    opp_hand_nonempty = opp_hand[opp_hand[:, 0] != -1]
    pool = (
        np.vstack([deck_remainder, opp_hand_nonempty])
        if len(opp_hand_nonempty) > 0
        else deck_remainder
    )

    # Not enough cards left for the opponent to complete: we win automatically.
    if len(pool) < needed:
        return True

    # Any completion that meets or beats us would either beat us outright or
    # complete after us (so we'd still claim on tie). The check is:
    #   we fail iff some completion strictly exceeds our strength.
    for combo_idx in combinations(range(len(pool)), needed):
        completion = pool[list(combo_idx)]
        candidate = (
            np.vstack([fixed_cards, completion]) if opp_fill > 0 else completion
        )
        if formation_strength(candidate) > our_strength:
            return False

    return True


def auto_claim(state: GameState) -> None:
    """Claim every stone the current player can legally claim, in stone-index order.

    Broad re-check: scans every stone, not just the one we played to, because a
    card placed (or drawn) elsewhere shrinks the opponent's candidate pool and
    can newly make a previous completion claimable. `can_claim` already handles
    the "stone is already claimed" / "our side is incomplete" early returns, so
    we just iterate.
    """
    p = state.current_player
    for stone_idx in range(N_STONES):
        if can_claim(state, stone_idx, p):
            state.claimed[stone_idx] = p


def skip_turn(state: GameState) -> None:
    """Pass the current player's turn when they have no legal moves.

    Still runs auto_claim so the stuck player can claim any stones they've
    already completed and that are provably won. Then advances the turn counter
    and swaps to the other player.
    """
    auto_claim(state)
    state.turn += 1
    state.current_player = 1 - state.current_player


def winner(state: GameState) -> int:
    """Return 0 or 1 if a player has won, else -1.

    A player wins by claiming 5 stones total or 3 consecutive stones.
    Only one player can win (turns alternate, so both can't cross the threshold
    in the same step), but we check both to keep the function standalone.
    """
    for p in range(N_PLAYERS):
        owns = state.claimed == p
        if owns.sum() >= 5:
            return p
        if np.any(owns[:-2] & owns[1:-1] & owns[2:]):
            return p
    return -1


def is_terminal(state: GameState) -> bool:
    """True iff some player has won (5 stones total or 3 adjacent)."""
    return winner(state) != -1
