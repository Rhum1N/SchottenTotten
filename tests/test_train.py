"""Unit tests for training/train.py — the training entry point.

These keep timesteps tiny so pytest stays fast; they assert the pipeline runs,
checkpoints, and evaluates, NOT that the agent improves (too few steps for that).
The real "does it learn" check is a full-length run.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("sb3_contrib")

from schotten_totten.agents.random_agent import RandomAgent
from schotten_totten.training.train import evaluate, make_opponent, train


def test_make_opponent():
    assert isinstance(make_opponent("random", seed=0), RandomAgent)
    with pytest.raises(ValueError):
        make_opponent("nope")


def test_train_runs_checkpoints_and_evaluates(tmp_path):
    model, info = train(
        total_timesteps=128,
        net_arch=(32,),
        n_steps=64,
        batch_size=32,
        n_eval_games=4,
        out_dir=str(tmp_path),
        run_name="smoke",
        verbose=0,
    )
    assert Path(info["model_path"]).exists()
    assert 0.0 <= info["before"] <= 1.0
    assert 0.0 <= info["after"] <= 1.0


def test_evaluate_returns_rate_in_range(tmp_path):
    model, _ = train(
        total_timesteps=64,
        net_arch=(32,),
        n_steps=64,
        batch_size=32,
        n_eval_games=2,
        out_dir=str(tmp_path),
        run_name="smoke2",
        verbose=0,
    )
    rate = evaluate(model, make_opponent("random", seed=1), n_games=6, seed=0)
    assert 0.0 <= rate <= 1.0
