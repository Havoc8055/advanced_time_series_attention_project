"""Entry point script for running the full experiment.

Usage
-----

    python run_experiment.py

This simply forwards to ``src.train.run_experiment`` and is meant to be
invoked from the project root directory.
"""

from src.train import run_experiment


if __name__ == "__main__":
    run_experiment()