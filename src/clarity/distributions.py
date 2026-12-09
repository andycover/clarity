"""Basic probability distribution sampling.

Learning focus: probability distributions, random sampling, NumPy vectorization.
Later extensions: custom distributions, scipy.stats wrappers, JAX backends.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sample_normal(
    mean: float = 0.0,
    std: float = 1.0,
    size: int | tuple[int, ...] = 1,
    seed: int | None = None,
) -> NDArray[np.floating]:
    """Sample from a normal (Gaussian) distribution.

    Parameters
    ----------
    mean : float
        Location parameter.
    std : float
        Scale parameter (standard deviation). Must be positive.
    size : int or tuple of ints
        Output shape.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Samples from N(mean, std^2).
    """
    if std <= 0:
        raise ValueError("std must be positive")
    rng = np.random.default_rng(seed)
    return rng.normal(loc=mean, scale=std, size=size)


def sample_uniform(
    low: float = 0.0,
    high: float = 1.0,
    size: int | tuple[int, ...] = 1,
    seed: int | None = None,
) -> NDArray[np.floating]:
    """Sample from a uniform distribution on [low, high).

    Parameters
    ----------
    low : float
        Lower bound.
    high : float
        Upper bound. Must be > low.
    size : int or tuple of ints
        Output shape.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Samples from Uniform(low, high).
    """
    if high <= low:
        raise ValueError("high must be greater than low")
    rng = np.random.default_rng(seed)
    return rng.uniform(low=low, high=high, size=size)
