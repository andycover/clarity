"""Monte Carlo simulation engine.

Learning focus: Monte Carlo methods, law of large numbers, vectorized simulation,
summary statistics, reproducibility via seeds.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray


class MonteCarloSimulator:
    """Simple Monte Carlo simulator for a user-defined model.

    The model is a callable that accepts a dictionary of input arrays
    (one sample per row) and returns an array of outputs.
    """

    def __init__(self, n_samples: int = 10_000, seed: int | None = None):
        self.n_samples = n_samples
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        model: Callable[[dict[str, NDArray]], NDArray],
        inputs: dict[str, NDArray],
    ) -> dict[str, float | NDArray]:
        """Run the simulation and return summary statistics.

        Parameters
        ----------
        model : callable
            Function that maps input arrays to output array.
        inputs : dict
            Mapping of variable names to arrays of shape (n_samples, ...).

        Returns
        -------
        dict
            Contains 'samples', 'mean', 'std', 'quantiles'.
        """
        # Basic shape check
        for name, arr in inputs.items():
            if arr.shape[0] != self.n_samples:
                raise ValueError(
                    f"Input '{name}' has {arr.shape[0]} samples, expected {self.n_samples}"
                )

        outputs = model(inputs)
        if outputs.ndim == 0:
            outputs = outputs.reshape(1)

        return {
            "samples": outputs,
            "mean": float(np.mean(outputs)),
            "std": float(np.std(outputs, ddof=1)),
            "quantiles": np.quantile(outputs, [0.05, 0.25, 0.5, 0.75, 0.95]),
        }
