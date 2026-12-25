# ga_framework

A modular, object-oriented genetic algorithm framework in Python built on NumPy.

## Package Structure

```text
ga_framework/
├── chromosomes/   # base.py, binary.py, integer.py, permutation.py, real.py
├── core/          # engine.py, individual.py, population.py, result.py, stopping.py, adaptive.py
├── operators/     # base.py, selection.py, crossover.py, mutation.py, replacement.py, localSearch.py
├── problems/      # base.py, rosenbrock.py, tsp.py, feature_selection.py, hyperparameter_opt.py
├── utils/         # statistics.py, visualization.py
└── variants.py    # Factory functions for the 5 GA variants (Simple, Elitist, Steady-State, Adaptive, Memetic)
experiments/       # Multi-seed study script (Part V + Application C2)
docs/              # Deliverable reports (D1 architecture, D3/D4 experimental report)
tests/             # Pytest unit and integration test suite
demo.py            # Live multi-problem demonstration (Deliverable D5)
pyproject.toml     # Package metadata and build configuration
```

## Installation

Requires Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install the package in editable mode (with development/test dependencies):

```bash
pip install -e ".[dev]"
```

## Running Tests, Demo & Experiments

```bash
# Run all unit and integration tests
pytest

# Run the live multi-problem demo (Deliverable D5)
python demo.py

# Run the full multi-seed experimental suite (Part V + Application C2)
python experiments/run_experiments.py
```
