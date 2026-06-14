# Schotten Totten

A Python implementation of Reiner Knizia's *Schotten Totten*, the two-player border-stones card game, used as a sandbox for building and comparing AI agents.

The point isn't the game on its own. It's a small, fully-defined two-player game with **imperfect information**: hidden hands and an unknown deck order. That makes it a nice testbed for self-play reinforcement learning, harder than perfect-information classics like Connect-4 but still small enough to reason about end to end.

## The game in one minute

Six colors, nine values, 54 distinct cards, no duplicates. Nine stones sit in a line between the two players, and each side of each stone holds up to three cards.

On your turn you play one card from your hand to a stone, then draw one. Three cards on one side make a formation. Strongest first:

1. **Wedge**: same color, three consecutive values
2. **Phalanx**: three of the same value
3. **Battalion**: three of the same color
4. **Skirmish**: three consecutive values, mixed colors
5. **Host**: anything else, scored by sum

You claim a stone once your completed formation is provably stronger than anything the opponent could still build there. Win by claiming five stones total, or three adjacent ones.

We don't model Tactic cards or the SchottenTotten 2 walls.

## What's here

**The engine** is complete and tested. State is numpy-backed and cheap to copy, rules are pure functions over that state, and agents only ever see a per-player `Observation`, never the ground truth. Imperfect information is built in from the start.

**Agents** so far:
- `RandomAgent`: uniform over legal moves.
- `HeuristicAgent`: scores each play by the weighted potential of the formations it could still complete, given the cards it can't see.
- `SB3Agent`: wraps a trained Stable-Baselines3 model so it plugs into the same interface.

**The RL pipeline** is built on Gymnasium and `MaskablePPO` (sb3-contrib). The opponent lives inside the environment as a swappable policy, the legal-action mask is wired through so the agent never wastes effort on illegal moves, and an evaluation harness plays round-robin tournaments and prints a win-rate matrix.

The pipeline runs end to end. Making the agent actually strong is in progress: a sparse win/loss reward alone leaves it stuck near random-level play, so we're working through the tuning and reward design that gets it off the floor.

## Where it's going

- **Reward shaping.** Currently trying a two-phase curriculum: pretrain on a dense "claim stones" reward, then fine-tune on the true sparse win/loss signal. Potential-based shaping (Ng et al.) is the theoretically clean alternative we may compare against.
- **Self-play.** Snapshot the model periodically and drop the frozen copy into the opponent slot, so training drifts from beating the heuristic to beating itself.
- **Stronger agents.** MCTS and other search-based players, measured against the same arena.

## Running things

```bash
# tests
python -m pytest tests/ -v

# train a PPO agent against the random opponent
python -m schotten_totten.training.train --timesteps 200000 --reward sparse

# evaluate a checkpoint against the baselines
python -m schotten_totten.training.evaluate runs/<name>/model.zip
```

There's no packaging yet. Running from the repo root works because `tests/` and `schotten_totten/` are both importable as top-level packages.

For architecture, design decisions, and open questions, see `CLAUDE.md`.
