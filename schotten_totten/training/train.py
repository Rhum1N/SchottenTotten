"""Train a MaskablePPO agent against a fixed opponent.

Slice 4 milestone: does the pipeline actually learn? Trains a policy, saves a
checkpoint, and reports win rate vs the (fixed) opponent before and after
training. The inline eval here is deliberately crude (just vs the training
opponent); the richer harness — multiple opponents, head-to-head — is slice 5.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sb3_contrib import MaskablePPO

from ..agents.base import Agent
from ..agents.heuristic import HeuristicAgent
from ..agents.random_agent import RandomAgent
from ..agents.sb3_agent import SB3Agent
from ..arena.tournament import play_match
from .env import SchottenTottenEnv


def make_opponent(name: str, seed: int | None = None) -> Agent:
    if name == "random":
        return RandomAgent(seed=seed)
    if name == "heuristic":
        return HeuristicAgent()
    raise ValueError(f"unknown opponent {name!r} (expected 'random' or 'heuristic')")


def evaluate(model, opponent: Agent, n_games: int = 100, seed: int = 0) -> float:
    """Win rate of `model` (deterministic) vs `opponent` over n_games."""
    return play_match(SB3Agent(model, deterministic=True), opponent, n_games, seed)


def train(
    total_timesteps: int = 200_000,
    opponent_name: str = "random",
    net_arch: tuple[int, ...] = (256, 256),
    seed: int = 0,
    run_name: str = "ppo_vs_random",
    out_dir: str = "runs",
    n_eval_games: int = 100,
    n_steps: int = 2048,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    n_epochs: int = 10,
    gamma: float = 0.99,
    ent_coef: float = 0.0,
    reward_mode: str = "sparse",
    init_from: str | None = None,
    tensorboard: bool = False,
    verbose: int = 1,
):
    """Train one model and return (model, info dict with before/after win rate).

    If `init_from` is a checkpoint path, training continues from it (phase 2 of
    the curriculum) with the (possibly different) `reward_mode` env; otherwise a
    fresh model is created.
    """
    env = SchottenTottenEnv(
        opponent=make_opponent(opponent_name, seed=seed), reward_mode=reward_mode
    )

    run_dir = Path(out_dir) / run_name
    tb_log = str(run_dir / "tb") if tensorboard else None

    if init_from is not None:
        model = MaskablePPO.load(init_from, env=env, tensorboard_log=tb_log)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            policy_kwargs={"net_arch": list(net_arch)},
            n_steps=n_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            n_epochs=n_epochs,
            gamma=gamma,
            ent_coef=ent_coef,
            seed=seed,
            tensorboard_log=tb_log,
            verbose=verbose,
        )

    # Fresh opponent instance for eval, seeded apart from the training opponent.
    eval_opponent = make_opponent(opponent_name, seed=seed + 10_000)
    before = evaluate(model, eval_opponent, n_games=n_eval_games, seed=seed)
    model.learn(total_timesteps=total_timesteps)
    after = evaluate(model, eval_opponent, n_games=n_eval_games, seed=seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / "model.zip"
    model.save(model_path)

    print(
        f"[{reward_mode}] win rate vs {opponent_name}: "
        f"before={before:.3f} after={after:.3f} "
        f"({total_timesteps} steps) -> {model_path}"
    )
    return model, {"before": before, "after": after, "model_path": str(model_path)}


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--opponent", choices=["random", "heuristic"], default="random")
    p.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="ppo_vs_random")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--eval-games", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--reward", choices=["sparse", "claims"], default="sparse")
    p.add_argument("--init-from", default=None, help="checkpoint to continue from")
    p.add_argument("--tensorboard", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        total_timesteps=args.timesteps,
        opponent_name=args.opponent,
        net_arch=tuple(args.net_arch),
        seed=args.seed,
        run_name=args.run_name,
        out_dir=args.out_dir,
        n_eval_games=args.eval_games,
        learning_rate=args.lr,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        reward_mode=args.reward,
        init_from=args.init_from,
        tensorboard=args.tensorboard,
    )
