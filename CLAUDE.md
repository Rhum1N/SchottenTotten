# Schotten Totten — project notes for Claude

A Python implementation of Reiner Knizia's *Schotten Totten* (2-player border-stones card game) used as a sandbox for building and comparing AI agents — random, heuristic, MCTS, RL, etc. The game is a small, fully-defined 2-player game with **imperfect information** (hidden hands + unknown deck order), which makes it a nice testbed for self-play RL beyond perfect-info classics like Connect-4.

This file is a living description of where the project is. Treat the choices below as **current defaults, not rules** — anything is revisitable when there's a reason.

## Repo layout (current)

```
schotten_totten/
  game/
    cards.py        # constants, deck construction, formation_strength
    state.py        # GameState dataclass (numpy-backed)        [skeleton]
    rules.py        # legal_action_mask, step, can_claim, ...   [skeleton]
    observation.py  # per-player projection of the state        [skeleton]
tests/
  test_cards.py     # cards & formation evaluation
```

Things still on the skeleton: `state.py`, `rules.py`, `observation.py`. Everything else (agents, RL wrapper, training, evaluation) doesn't exist yet — we're building the engine first so it can be tested in isolation.

## Game rules quick reference

- Deck: 6 colors × 9 values = 54 cards, no duplicates.
- 9 stones in a line between the two players. Each side of each stone holds up to 3 cards.
- Turn = play 1 card from hand to a non-claimed stone with a free slot on your side, then draw 1.
- A formation = 3 cards on one side of a stone. Strengths, strongest first:
  1. **Wedge** — same color + 3 consecutive distinct values
  2. **Phalanx** — 3 of the same value
  3. **Battalion** — 3 of the same color
  4. **Skirmish** — 3 consecutive distinct values, mixed colors
  5. **Host** — anything else; just the sum
  Tie-break within a type: higher sum; if still tied, the side that completed first wins.
- A player can claim a stone when their completed formation is **provably stronger than any 3-card formation the opponent could still form** with cards available to them (deck remainder + opponent's hand + cards already on opponent's side of that stone).
- Win = 5 stones total OR 3 adjacent stones.
- We are **not** modelling Tactic cards / SchottenTotten 2 walls.

## Current design choices

These are the working defaults. If a better idea comes up, change them.

- **State storage** — mutable `GameState` dataclass backed by numpy arrays. Cloning is `np.copy` per array. We chose this over immutable / pure-Python objects because RL self-play wants cheap state copies.
- **Card representation** — each card is `(color, value)` int8 pair (color ∈ [0,5], value ∈ [1,9]). We picked tuples over a single int 0–53 because they print readably during debugging. Empty slots are sentinel `(-1,-1)`.
- **Action space** — single int in `[0, N_STONES * HAND_SIZE)` = 54, decoded as `(stone_idx, hand_slot)` via `divmod(action, HAND_SIZE)`. Stone-major so a fixed stone is a contiguous slice and the mask reshapes cleanly to `(N_STONES, HAND_SIZE)` for a 2D policy head. Hands are kept in **fixed slots** (empties = sentinel) so the action index is stable across plays.
- **Auto-claim** — after each play, `step()` re-checks **every** unclaimed stone where the active player has a complete formation, and claims those that pass `can_claim`, in stone-index order. We re-check broadly (not just the stone we played to) because a card placed elsewhere shrinks the opponent's candidate pool and can newly make a previous completion claimable. There is no explicit claim action and the action space stays small. If a strategic reason to delay a claim ever shows up, we'd revisit.
- **Imperfect info from day one** — `GameState` (ground truth) is separate from `Observation` (what one player sees: own hand, public board, hand/deck *sizes* only for opponent/deck). Even before any RL code lands, agents should consume `Observation`, not `GameState`.
- **Pre-shuffled deck + draw pointer** — the deck is shuffled once at `new_game()` and consumed with an int pointer. Replaying a game from a seed is then deterministic.
- **Completion timestamp** — `GameState.completed_at` is a `(N_STONES, N_PLAYERS) int16` recording the turn index at which each side first reached 3 cards (`-1` if not yet). Used for the "first to complete" tie-break in claims.
- **Claim check** — currently brute force in `rules.can_claim`: enumerate the 3-card formations the opponent could still form from the candidate pool. There's a `TODO` to swap in a smart top-down version (~100× faster) once self-play makes performance matter.
- **RNG** — a single `np.random.Generator` lives on the state, seeded by `new_game(seed)`. `clone()` shares the RNG by default; deep-copy it if you need parallel rollouts.

## Conventions, loosely held

- Rules are **pure functions over state** (`rules.py`), not methods on a `Game` class. Easier to test, easier for search to roll out without instantiating heavy objects.
- Constants live in `cards.py` (`N_COLORS`, `HAND_SIZE`, formation type ints, …). Import from there rather than redefining.
- Tests are pytest-style under `tests/`. Each test is small and asserts one thing.
- We prefer obvious code over clever code while the engine is young — performance work after correctness is tested.

## Running things

```bash
python -m pytest tests/ -v
```

There's no packaging / `pyproject.toml` yet — running pytest from the repo root works because `tests/` and `schotten_totten/` are both importable as top-level packages.

## Open questions to revisit later

- **Claim optimization**: brute-force is fine until RL self-play is running. The smart version walks formation types top-down against the candidate pool.
- **Auto-claim narrowing**: the broad re-check on every `step()` is correct but redundant. Most claim opportunities open at the moment we complete a formation; the rest open only when an opponent-relevant card leaves the candidate pool (i.e. is drawn or played). A cheaper variant tracks which stones are "claim-pending" (own side complete, not yet claimable) and re-tests only those after the candidate pool changes. Worth doing once self-play makes step latency matter.
- **RNG cloning**: if/when we run parallel rollouts (MCTS, vector envs), `clone()` will need a `spawn()`-style RNG so branches don't share a stream.
- **Tactic cards**: out of scope for now; the action-encoding and observation shapes will need rethinking if we ever add them.
