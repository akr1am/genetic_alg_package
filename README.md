# ga_framework

A modular, object-oriented genetic algorithm framework in Python built on NumPy.

## Package Structure

```text
ga_framework/
├── chromosomes/   # Chromosome representations (base, binary, integer, permutation, real)
├── core/          # Engine, individual, population, results, and stopping criteria
├── operators/     # Selection, crossover, mutation, and replacement operators
└── problems/      # Optimization problem base class and benchmarks (e.g., Rosenbrock)
tests/             # Pytest unit and integration test suite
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

## Running Tests

Run the full test suite with `pytest`:

```bash
pytest
```
