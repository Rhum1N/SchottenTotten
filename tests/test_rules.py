"""Unit tests for rules.py — action encoding and legal-action mask."""
from __future__ import annotations

import numpy as np

from schotten_totten.game.cards import FORMATION_SIZE, HAND_SIZE, N_STONES
from schotten_totten.game.rules import (
    N_ACTIONS,
    decode_action,
    encode_action,
    legal_action_mask,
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
