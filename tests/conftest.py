"""Shared pytest fixtures: seeded random generators. No market data is used (all experiments are synthetic)."""
import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: tests that need market data (none are used here)")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
