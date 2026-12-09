"""Clarity: Probabilistic Decision & System Explorer.

A modular open-source toolkit for uncertainty-aware modeling, simulation,
and decision support. Designed as both a practical tool and a deep learning
vehicle for probability, statistics, linear algebra, and computational methods.
"""

__version__ = "0.1.0"

from clarity.distributions import sample_normal, sample_uniform
from clarity.simulation import MonteCarloSimulator

__all__ = [
    "sample_normal",
    "sample_uniform",
    "MonteCarloSimulator",
]
