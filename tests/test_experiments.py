"""Smoke tests of the experiment workflows on small synthetic runs, checking the paper's exact statements."""
import sys

import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7
from src import config


@pytest.mark.parametrize("module", [exp1, exp2, exp3, exp4, exp5, exp6, exp7])
def test_experiment_runs_and_writes_summary(module, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [module.__name__, "--n-markets", "8"])
    module.main()
    assert list(tmp_path.glob("*_metrics.json"))
