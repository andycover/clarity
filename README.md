# Clarity

Probabilistic Decision & System Explorer — a modular open-source toolkit for uncertainty-aware modeling, simulation, and decision support.

**Primary goal**: deep learning of probability, statistics, linear algebra, algorithms, and mathematical modeling while building something useful.  
**Secondary goal**: a practical tool people can use for decisions under uncertainty.

## Why this project?

Uncertainty is fundamental to reality and to good decision-making. This repository is structured so that implementing each module forces you to engage deeply with the underlying mathematics and computational ideas, while the resulting library remains transparent and extensible.

## Tech stack

- Python 3.11+
- NumPy + SciPy (core numerics)
- Optional: JAX or Numba for acceleration, Streamlit for UI, Matplotlib/Plotly for visualization
- Modern packaging (`pyproject.toml`, src layout)

See the full discussion of longevity, extensibility, and scalability in the project notes (or previous conversation context).

## Repository structure

```
clarity-repo/
├── pyproject.toml          # Project metadata and dependencies
├── README.md
├── LICENSE
├── .gitignore
├── src/clarity/            # Core library (import as `import clarity`)
│   ├── __init__.py
│   ├── distributions.py    # Sampling from distributions
│   └── simulation.py       # Monte Carlo engine
├── tests/                  # pytest tests
├── examples/               # Runnable examples
├── docs/                   # Additional documentation
├── app/                    # Optional interactive interface
└── benchmarks/             # Performance checks (empty for now)
```

## Getting started

### 1. Clone and set up the environment

```bash
cd clarity-repo
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"     # Editable install with test tools
```

### 2. Run the basic example

```bash
python examples/basic_monte_carlo.py
```

### 3. Run the tests

```bash
pytest
```

### 4. Explore the code

- Start with `src/clarity/distributions.py` and `src/clarity/simulation.py`.
- Read the docstrings — they highlight the learning focus of each piece.
- Extend the simulator or add a new distribution as your first contribution to your own learning.

## Learning path (suggested modules)

1. **Core probabilistic engine** (current boilerplate)  
   Distributions, sampling, Monte Carlo, summary statistics.

2. **Decision and risk metrics**  
   Expected value, quantiles, probability of shortfall, comparing alternatives.

3. **Linear structure**  
   Covariance, linear regression, PCA — linear algebra in action.

4. **Bayesian updating**  
   Priors, likelihoods, posteriors.

5. **Dynamical / system models**  
   Discrete-time stochastic processes, sensitivity analysis.

6. **Interface and extensibility**  
   Better visualization, documentation of the math, optional acceleration backends.

Each stage should include:
- Implementation from reasonably first principles (or thin wrappers with clear explanations).
- Tests that check numerical correctness.
- A short written reflection on what you learned about the concept and about modeling reality.

## Development notes

- Prefer vectorized NumPy operations.
- Always expose a `seed` argument for reproducibility.
- Keep the core library free of UI dependencies.
- Document the mathematics in docstrings or in `docs/`.
- When you add acceleration (JAX/Numba), keep a pure-NumPy path for clarity and testing.

## Contributing / next steps for you

1. Make the package installable and verify the example + tests pass.
2. Add one new distribution or a simple risk metric.
3. Write a short note in `docs/` explaining the math behind what you just implemented.
4. Open the repository on GitHub when ready and keep iterating.

## License

MIT — see LICENSE file.
