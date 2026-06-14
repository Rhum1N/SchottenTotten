"""Evaluate trained checkpoints against the baseline agents and each other.

Loads one or more MaskablePPO checkpoints, wraps them as agents, and runs a
round-robin against the random and heuristic baselines. The instrument to stare
at while tuning: it answers "did this change actually help, and against whom?".
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..agents.heuristic import HeuristicAgent
from ..agents.random_agent import RandomAgent
from ..agents.sb3_agent import SB3Agent
from ..arena.tournament import format_matrix, round_robin


def load_agent(model_path: str, deterministic: bool = True) -> SB3Agent:
    """Load a MaskablePPO checkpoint and wrap it as an Agent."""
    from sb3_contrib import MaskablePPO

    return SB3Agent(MaskablePPO.load(model_path), deterministic=deterministic)


def evaluate_checkpoints(
    model_paths: list[str], n_games: int = 100, seed: int = 0, heuristic_k: int = 3
):
    """Round-robin of {random, heuristic, each checkpoint}. Returns (names, matrix)."""
    agents = {
        "random": RandomAgent(seed=seed),
        "heuristic": HeuristicAgent(k=heuristic_k),
    }
    for path in model_paths:
        agents[Path(path).parent.name or Path(path).stem] = load_agent(path)
    return round_robin(agents, n_games=n_games, seed=seed)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="*", help="paths to model.zip checkpoints")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    names, matrix = evaluate_checkpoints(args.models, n_games=args.games, seed=args.seed)
    print(f"Win-rate matrix (row vs column), {args.games} games each:\n")
    print(format_matrix(names, matrix))
