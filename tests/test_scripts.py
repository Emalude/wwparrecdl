"""Smoke tests: the command-line scripts run end to end on a tiny dataset."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wwparrecdl.datasets import load_dataset

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def run(script, *args):
    result = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def dataset_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "tiny.npz"
    # beta near 1 and a low threshold keep most samples inside the training filter
    run("simulate_dataset.py", "--out", path, "--n-samples", 60, "--n-trials", 150, "--threshold", 8,
        "--coherence", 0.05, "--fix", "beta=1.02", "--workers", 2, "--seed", 1)
    return path


def test_simulate_dataset(dataset_path):
    dataset = load_dataset(dataset_path)
    assert dataset["parameters"].shape == (60, 4) and dataset["features"].shape == (60, 14)
    assert (dataset["parameters"][:, 3] == 1.02).all()
    assert list(dataset["fixed"]) == ["beta=1.02"]


def test_simulate_dataset_rejects_bad_fix(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPTS / "simulate_dataset.py"), "--out", str(tmp_path / "x.npz"),
                             "--fix", "gamma=1"], capture_output=True, text=True)
    assert result.returncode != 0 and "NAME=VALUE" in result.stderr


def test_train_recovery(dataset_path, tmp_path):
    pytest.importorskip("torch")
    out = run("train_recovery.py", "--data", dataset_path, "--out-dir", tmp_path, "--epochs", 3,
              "--hidden", 8, 8, 8, "--quiet")
    assert "jll" in out and "beta" not in out  # beta was fixed in the dataset
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics["scores"]) == {"jll", "jlr", "ndt"}
    assert (tmp_path / "model.pt").exists()


def test_tune_recovery(dataset_path, tmp_path):
    pytest.importorskip("torch")
    out = run("tune_recovery.py", "--data", dataset_path, "--outputs", "jll", "jlr", "ndt", "--n-trials", 2,
              "--epochs", 2, "--out", tmp_path / "tuning.csv")
    assert "Best configuration" in out
    rows = np.genfromtxt(tmp_path / "tuning.csv", delimiter=",", names=True)
    assert len(rows) == 2 and "validation_loss" in rows.dtype.names
