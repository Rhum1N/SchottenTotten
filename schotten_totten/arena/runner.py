"""Single-game runner. Bridges agents and the game engine."""
from __future__ import annotations

from schotten_totten.agents.base import Agent
from schotten_totten.game.observation import observe
from schotten_totten.game.rules import is_terminal, legal_action_mask, skip_turn, step, winner
from schotten_totten.game.state import GameState


def play_game(agent_0: Agent, agent_1: Agent, seed: int) -> int:
    """Play one full game. Returns the winning player index (0 or 1)."""
    state = GameState.new_game(seed=seed)
    agents = [agent_0, agent_1]
    while not is_terminal(state):
        mask = legal_action_mask(state)
        if not mask.any():
            skip_turn(state)
            continue
        p = state.current_player
        obs = observe(state, p)
        action = agents[p].act(obs, mask)
        step(state, action)
    return winner(state)
