"""Unit tests for rules.py — action encoding, legal mask, claim check."""
from __future__ import annotations

import numpy as np
import pytest

from schotten_totten.game.cards import FORMATION_SIZE, HAND_SIZE, N_CARDS, N_STONES
from schotten_totten.game.rules import (
    N_ACTIONS,
    auto_claim,
    can_claim,
    decode_action,
    encode_action,
    is_terminal,
    legal_action_mask,
    step,
    winner,
)
from schotten_totten.game.state import GameState


# --- action encoding --------------------------------------------------------

def test_n_actions():
    assert N_ACTIONS == N_STONES * HAND_SIZE


def test_encode_decode_roundtrip():
    for stone_idx in range(N_STONES):
        for hand_slot in range(HAND_SIZE):
            a = encode_action(stone_idx, hand_slot)
            assert decode_action(a) == (stone_idx, hand_slot)


def test_encoding_is_stone_major():
    # Within one stone, hand slots are contiguous: stone s occupies [s*H, (s+1)*H).
    for s in range(N_STONES):
        actions = [encode_action(s, h) for h in range(HAND_SIZE)]
        assert actions == list(range(s * HAND_SIZE, (s + 1) * HAND_SIZE))


def test_encoding_covers_full_range():
    seen = {encode_action(s, h) for s in range(N_STONES) for h in range(HAND_SIZE)}
    assert seen == set(range(N_ACTIONS))


# --- legal_action_mask ------------------------------------------------------

def test_initial_mask_all_legal():
    s = GameState.new_game(seed=0)
    mask = legal_action_mask(s)
    assert mask.shape == (N_ACTIONS,)
    assert mask.dtype == bool
    assert mask.all()


def test_empty_hand_slot_blocks_all_stones():
    s = GameState.new_game(seed=0)
    s.hands[0, 2] = [-1, -1]  # empty out current player's slot 2
    mask = legal_action_mask(s)
    for stone_idx in range(N_STONES):
        assert not mask[encode_action(stone_idx, 2)]
    # Other slots still legal everywhere.
    for stone_idx in range(N_STONES):
        for h in (0, 1, 3, 4, 5):
            assert mask[encode_action(stone_idx, h)]


def test_claimed_stone_blocks_all_hand_slots():
    s = GameState.new_game(seed=0)
    s.claimed[3] = 1
    mask = legal_action_mask(s)
    for h in range(HAND_SIZE):
        assert not mask[encode_action(3, h)]
    # Untouched stone still fully legal.
    for h in range(HAND_SIZE):
        assert mask[encode_action(0, h)]


def test_full_own_side_blocks_that_stone():
    s = GameState.new_game(seed=0)
    s.stone_fill[5, s.current_player] = FORMATION_SIZE
    mask = legal_action_mask(s)
    for h in range(HAND_SIZE):
        assert not mask[encode_action(5, h)]


def test_full_opponent_side_does_not_block_us():
    s = GameState.new_game(seed=0)
    opp = 1 - s.current_player
    s.stone_fill[7, opp] = FORMATION_SIZE
    mask = legal_action_mask(s)
    for h in range(HAND_SIZE):
        assert mask[encode_action(7, h)]


def test_mask_follows_current_player():
    s = GameState.new_game(seed=0)
    # Empty player-1 slot 0; player 0 is to move, so mask should NOT reflect this.
    s.hands[1, 0] = [-1, -1]
    mask_p0 = legal_action_mask(s)
    assert mask_p0.all()
    # Switch to player 1 — now slot 0 should be illegal everywhere.
    s.current_player = 1
    mask_p1 = legal_action_mask(s)
    for stone_idx in range(N_STONES):
        assert not mask_p1[encode_action(stone_idx, 0)]


def test_mask_layout_matches_2d_reshape():
    # Reshape contract: mask.reshape(N_STONES, HAND_SIZE)[s, h] == mask[encode_action(s, h)]
    s = GameState.new_game(seed=0)
    s.claimed[2] = 0
    s.hands[s.current_player, 4] = [-1, -1]
    mask = legal_action_mask(s)
    grid = mask.reshape(N_STONES, HAND_SIZE)
    for stone_idx in range(N_STONES):
        for h in range(HAND_SIZE):
            assert grid[stone_idx, h] == mask[encode_action(stone_idx, h)]


# --- can_claim --------------------------------------------------------------

def _empty_state() -> GameState:
    """Fresh state with everything cleared. Use _place / _set_pool to fill in."""
    s = GameState.new_game(seed=0)
    s.hands[:] = -1
    s.stones[:] = -1
    s.stone_fill[:] = 0
    s.completed_at[:] = -1
    s.claimed[:] = -1
    s.deck[:] = -1
    s.deck_ptr = N_CARDS  # empty deck by default
    return s


def _place(state: GameState, stone: int, player: int, cards, turn_completed: int | None = None) -> None:
    """Place a list of (color, value) cards on player's side of `stone`."""
    arr = np.array(cards, dtype=np.int8)
    n = len(arr)
    state.stones[stone, player, :n] = arr
    state.stone_fill[stone, player] = n
    if n == FORMATION_SIZE and turn_completed is not None:
        state.completed_at[stone, player] = turn_completed


def _set_pool(state: GameState, deck_cards=(), opp_hand=()) -> None:
    """Define the candidate pool: deck remainder cards + opponent hand cards."""
    if deck_cards:
        deck_arr = np.array(deck_cards, dtype=np.int8).reshape(-1, 2)
        n = len(deck_arr)
        state.deck[N_CARDS - n :] = deck_arr
        state.deck_ptr = N_CARDS - n
    if opp_hand:
        hand_arr = np.array(opp_hand, dtype=np.int8).reshape(-1, 2)
        state.hands[1, : len(hand_arr)] = hand_arr


def test_can_claim_false_if_already_claimed():
    s = _empty_state()
    _place(s, 0, 0, [(0, 7), (0, 8), (0, 9)], turn_completed=5)
    s.claimed[0] = 0
    assert not can_claim(s, 0, 0)


def test_can_claim_false_if_our_side_incomplete():
    s = _empty_state()
    _place(s, 0, 0, [(0, 7), (0, 8)])
    assert not can_claim(s, 0, 0)


def test_can_claim_clear_win_with_empty_pool():
    # Wedge in red 7-8-9 vs no cards available to opponent.
    s = _empty_state()
    _place(s, 0, 0, [(0, 7), (0, 8), (0, 9)], turn_completed=5)
    assert can_claim(s, 0, 0)


def test_can_claim_clear_loss_when_pool_can_form_wedge():
    # Our weak host (sum 7) vs a green 7-8-9 sitting in the deck.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 2), (2, 4)], turn_completed=5)  # HOST 7
    _set_pool(s, deck_cards=[(3, 7), (3, 8), (3, 9)])
    assert not can_claim(s, 0, 0)


def test_can_claim_tie_with_incomplete_opp_we_win():
    # Both sides could be PHALANX of 1s — but opp would complete after us.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 1), (2, 1)], turn_completed=5)
    _set_pool(s, deck_cards=[(3, 1), (4, 1), (5, 1)])
    assert can_claim(s, 0, 0)


def test_can_claim_tie_both_complete_we_completed_first():
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 1), (2, 1)], turn_completed=5)
    _place(s, 0, 1, [(3, 1), (4, 1), (5, 1)], turn_completed=8)
    assert can_claim(s, 0, 0)


def test_can_claim_tie_both_complete_opp_completed_first():
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 1), (2, 1)], turn_completed=8)
    _place(s, 0, 1, [(3, 1), (4, 1), (5, 1)], turn_completed=5)
    assert not can_claim(s, 0, 0)


def test_can_claim_pool_too_small_to_complete():
    # Opp has 0 cards on stone, only 2 cards reachable — can never make 3.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (0, 2), (0, 3)], turn_completed=5)
    _set_pool(s, deck_cards=[(0, 4), (0, 5)])
    assert can_claim(s, 0, 0)


def test_can_claim_uses_opp_already_placed_cards():
    # Opp has green 4-5 down; one card in deck (green 6) completes a WEDGE that beats our SKIRMISH.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 2), (2, 3)], turn_completed=5)  # SKIRMISH 6
    _place(s, 0, 1, [(3, 4), (3, 5)])
    _set_pool(s, deck_cards=[(3, 6)])
    assert not can_claim(s, 0, 0)


def test_can_claim_pool_includes_opp_hand():
    # Same scenario, but the completing card is in opp's hand instead of the deck.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 2), (2, 3)], turn_completed=5)
    _place(s, 0, 1, [(3, 4), (3, 5)])
    _set_pool(s, opp_hand=[(3, 6)])
    assert not can_claim(s, 0, 0)


def test_can_claim_strong_formation_beats_any_completion():
    # Our WEDGE 24 in red. Opp has nothing, full pool of stronger-looking cards
    # but a wedge needs same color AND consecutive — pool has no such triple.
    s = _empty_state()
    _place(s, 0, 0, [(0, 7), (0, 8), (0, 9)], turn_completed=5)  # WEDGE 24
    # Pool: 9s of every other color. Best opp could form: PHALANX of 9s (sum 27)
    # which is type 3 vs our type 4 — we still beat them.
    _set_pool(s, deck_cards=[(1, 9), (2, 9), (3, 9), (4, 9), (5, 9)])
    assert can_claim(s, 0, 0)


# --- step + auto_claim ------------------------------------------------------

def test_step_places_card_and_advances_turn():
    s = _empty_state()
    s.hands[0, 0] = [3, 5]
    s.deck[N_CARDS - 1] = [4, 7]
    s.deck_ptr = N_CARDS - 1

    step(s, encode_action(2, 0))

    assert tuple(s.stones[2, 0, 0]) == (3, 5)
    assert s.stone_fill[2, 0] == 1
    assert s.completed_at[2, 0] == -1
    # Drew the next deck card into the freshly emptied hand slot.
    assert tuple(s.hands[0, 0]) == (4, 7)
    assert s.deck_ptr == N_CARDS
    assert s.turn == 1
    assert s.current_player == 1


def test_step_completing_formation_stamps_completed_at():
    s = _empty_state()
    s.stones[2, 0, 0] = [0, 7]
    s.stones[2, 0, 1] = [0, 8]
    s.stone_fill[2, 0] = 2
    s.hands[0, 0] = [0, 9]
    s.turn = 4

    step(s, encode_action(2, 0))

    assert s.stone_fill[2, 0] == FORMATION_SIZE
    assert s.completed_at[2, 0] == 4


def test_step_with_empty_deck_does_not_draw():
    s = _empty_state()
    s.hands[0, 0] = [3, 5]
    # deck_ptr = N_CARDS by default — deck empty.

    step(s, encode_action(2, 0))

    assert tuple(s.hands[0, 0]) == (-1, -1)
    assert s.deck_ptr == N_CARDS


def test_step_raises_on_claimed_stone():
    s = _empty_state()
    s.hands[0, 0] = [3, 5]
    s.claimed[2] = 1
    with pytest.raises(ValueError):
        step(s, encode_action(2, 0))


def test_step_raises_on_full_own_side():
    s = _empty_state()
    s.hands[0, 0] = [3, 5]
    s.stone_fill[2, 0] = FORMATION_SIZE
    with pytest.raises(ValueError):
        step(s, encode_action(2, 0))


def test_step_raises_on_empty_hand_slot():
    s = _empty_state()
    # hand[0, 0] is sentinel by default.
    with pytest.raises(ValueError):
        step(s, encode_action(2, 0))


def test_step_auto_claims_completed_winning_formation():
    # Player 0 places the third card of a wedge with a tiny opp pool — auto-claim wins.
    s = _empty_state()
    s.stones[2, 0, 0] = [0, 7]
    s.stones[2, 0, 1] = [0, 8]
    s.stone_fill[2, 0] = 2
    s.hands[0, 0] = [0, 9]

    step(s, encode_action(2, 0))

    assert s.claimed[2] == 0


def test_step_does_not_claim_incomplete_formation():
    s = _empty_state()
    s.hands[0, 0] = [0, 5]
    step(s, encode_action(2, 0))
    assert s.claimed[2] == -1


def test_auto_claim_scans_all_stones_not_just_recent():
    # Stone 0 holds an already-claimable PHALANX of 1s (pool empty), but claimed[0] == -1.
    # Playing on stone 5 should still trigger the claim on stone 0.
    s = _empty_state()
    _place(s, 0, 0, [(0, 1), (1, 1), (2, 1)], turn_completed=0)
    s.hands[0, 0] = [3, 5]

    step(s, encode_action(5, 0))

    assert s.claimed[0] == 0
    assert s.claimed[5] == -1  # only 1 card placed there


def test_auto_claim_directly_claims_for_current_player():
    # auto_claim respects current_player, not just player 0.
    s = _empty_state()
    _place(s, 4, 1, [(0, 7), (0, 8), (0, 9)], turn_completed=3)  # opp WEDGE
    s.current_player = 1
    auto_claim(s)
    assert s.claimed[4] == 1


# --- winner + is_terminal ---------------------------------------------------

def test_winner_fresh_game():
    s = GameState.new_game(seed=0)
    assert winner(s) == -1
    assert not is_terminal(s)


def test_winner_five_stones_player0():
    s = _empty_state()
    s.claimed[[0, 2, 4, 6, 8]] = 0
    assert winner(s) == 0
    assert is_terminal(s)


def test_winner_five_stones_player1():
    s = _empty_state()
    s.claimed[[1, 3, 5, 7, 0]] = 1
    assert winner(s) == 1
    assert is_terminal(s)


def test_winner_three_adjacent_player0():
    s = _empty_state()
    s.claimed[[3, 4, 5]] = 0
    assert winner(s) == 0


def test_winner_three_adjacent_at_start():
    s = _empty_state()
    s.claimed[[0, 1, 2]] = 1
    assert winner(s) == 1


def test_winner_three_adjacent_at_end():
    s = _empty_state()
    s.claimed[[6, 7, 8]] = 0
    assert winner(s) == 0


def test_winner_four_stones_no_adjacent_cluster():
    s = _empty_state()
    s.claimed[[0, 2, 4, 6]] = 0  # 4 stones, no group of 3 consecutive
    assert winner(s) == -1
    assert not is_terminal(s)


def test_winner_two_adjacent_not_enough():
    s = _empty_state()
    s.claimed[[4, 5]] = 0
    assert winner(s) == -1


def test_winner_four_stones_with_adjacent_cluster():
    s = _empty_state()
    s.claimed[[1, 2, 3, 7]] = 0  # 4 stones, but {1,2,3} is adjacent
    assert winner(s) == 0
