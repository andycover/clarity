"""Basic Monte Carlo example: estimating expected value of a simple function.

Run with: python examples/basic_monte_carlo.py
"""

from clarity.distributions import sample_normal
from clarity.simulation import MonteCarloSimulator


def profit_model(inputs):
    """Simple model: profit = revenue - cost + noise."""
    revenue = inputs["revenue"]
    cost = inputs["cost"]
    return revenue - cost


def main():
    n = 10_000
    revenue = sample_normal(mean=100.0, std=15.0, size=n, seed=42)
    cost = sample_normal(mean=60.0, std=10.0, size=n, seed=43)

    sim = MonteCarloSimulator(n_samples=n, seed=42)
    result = sim.run(profit_model, {"revenue": revenue, "cost": cost})

    print(f"Mean profit: {result['mean']:.2f}")
    print(f"Std: {result['std']:.2f}")
    print(f"5%/50%/95% quantiles: {result['quantiles'][[0, 2, 4]]}")


if __name__ == "__main__":
    main()
