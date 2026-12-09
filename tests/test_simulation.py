"""Basic tests for the simulation engine."""

import numpy as np
import pytest

from clarity.distributions import sample_normal
from clarity.simulation import MonteCarloSimulator


def test_sample_normal_shape_and_seed():
    samples = sample_normal(mean=0.0, std=1.0, size=1000, seed=42)
    assert samples.shape == (1000,)
    # Rough sanity check on mean
    assert abs(samples.mean()) < 0.1


def test_monte_carlo_mean_of_normals():
    def identity_model(inputs):
        return inputs["x"]

    n = 5_000
    x = sample_normal(mean=2.0, std=0.5, size=n, seed=123)
    sim = MonteCarloSimulator(n_samples=n, seed=123)
    result = sim.run(identity_model, {"x": x})

    assert abs(result["mean"] - 2.0) < 0.05
    assert result["samples"].shape == (n,)
