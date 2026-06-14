"""Unit tests for training/evaluate.py — the checkpoint evaluation harness."""
from __future__ import annotations

import numpy as np
import pytest

from schotten_totten.training.evaluate import evaluate_checkpoints


def test_baselines_only_no_models():
    # No checkpoints: just random vs heuristic. Needs no SB3.
    names, matrix = evaluate_checkpoints([], n_games=10, seed=0)
    assert names == ["random", "heuristic"]
    assert matrix.shape == (2, 2)
    assert 0.0 <= matrix[1, 0] <= 1.0  # heuristic vs random


def test_round_trip_with_real_checkpoint(tmp_path):
    pytest.importorskip("sb3_contrib")
    from schotten_totten.training.train import train

    _, info = train(
        total_timesteps=64,
        net_arch=(32,),
        n_steps=64,
        batch_size=32,
        n_eval_games=2,
        out_dir=str(tmp_path),
        run_name="ckpt",
        verbose=0,
    )
    names, matrix = evaluate_checkpoints([info["model_path"]], n_games=4, seed=0)
    assert "ckpt" in names
    assert len(names) == 3
    # every off-diagonal entry is a valid win rate
    off_diag = matrix[~np.isnan(matrix)]
    assert np.all((off_diag >= 0.0) & (off_diag <= 1.0))
