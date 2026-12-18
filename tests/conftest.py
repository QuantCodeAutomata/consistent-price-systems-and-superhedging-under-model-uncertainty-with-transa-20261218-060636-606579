"""Shared pytest fixtures: seeded random generators. No market data is used (all experiments are synthetic)."""
import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
