"""Head-to-head stats between agents. Pure: engine + agents only, no SB3.

`play_match` is the one place game outcomes get counted, with seats alternated so
first-move advantage cancels. `round_robin` builds a win-rate matrix over a set
of named agents. Schotten Totten always has a winner, so the matrix is
anti-symmetric around 0.5 (win rate of a vs b == 1 - win rate of b vs a).
"""
from __future__ import annotations

import numpy as np

from ..agents.base import Agent
from .runner import play_game


def play_match(agent_a: Agent, agent_b: Agent, n_games: int = 100, seed: int = 0) -> float:
    """Win rate of `agent_a` against `agent_b` over n_games, alternating seats.

    Even games: agent_a is player 0. Odd games: agent_a is player 1. Each game
    uses a distinct seed (so distinct deals), making the rate an average over
    deals rather than a single deterministic outcome.
    """
    wins_a = 0
    for i in range(n_games):
        if i % 2 == 0:
            wins_a += play_game(agent_a, agent_b, seed=seed + i) == 0
        else:
            wins_a += play_game(agent_b, agent_a, seed=seed + i) == 1
    return wins_a / n_games


def round_robin(
    agents: dict[str, Agent], n_games: int = 100, seed: int = 0
) -> tuple[list[str], np.ndarray]:
    """Every agent vs every other. Returns (names, matrix) where matrix[i, j] is
    the win rate of agents[names[i]] against agents[names[j]]. Diagonal is NaN."""
    names = list(agents)
    n = len(names)
    matrix = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            matrix[i, j] = play_match(agents[names[i]], agents[names[j]], n_games, seed)
    return names, matrix


def format_matrix(names: list[str], matrix: np.ndarray) -> str:
    """Render a round-robin matrix as a text table. Rows are win rate vs column."""
    width = max(8, *(len(n) for n in names))
    header = " " * width + " | " + " | ".join(f"{n:>{width}}" for n in names)
    lines = [header, "-" * len(header)]
    for i, name in enumerate(names):
        cells = []
        for j in range(len(names)):
            v = matrix[i, j]
            cells.append(" " * width if np.isnan(v) else f"{v:>{width}.3f}")
        lines.append(f"{name:>{width}} | " + " | ".join(cells))
    return "\n".join(lines)
