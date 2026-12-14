import itertools
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed
from skimage.metrics import structural_similarity as ssim
from itertools import permutations

import parameters as params
from PSO.PSO_solver import PSO_Solver

# Do a test run with "PSO_JOBS=4 OMP_NUM_THREADS=1 python -m pytest -s -q PSO/PSO_benchmark.py"
# Do a full run with "PSO_FULL=1 PSO_JOBS=12 OMP_NUM_THREADS=1 python -m pytest -s -q PSO/PSO_benchmark.py"
# and optionally open a tmux window: "tmux new -s mcmc", monitor CPU usage with "top" and check memory usage with "free -h".

# Test if the code works on a small grid if FULL=False, else run a full hyperparameter sweep and save results to CSV.
FULL = os.environ.get("PSO_FULL") == "1"
# Parallel jobs: use all but one CPU by default, or the value of PSO_JOBS if set in the environment.
N_JOBS = int(os.environ.get("PSO_JOBS", max(1, (os.cpu_count() or 2) - 1)))

if FULL:
    GRID = dict(
        n_particles=[10, 20, 50, 100],
        n_iterations=[100, 200, 400, 600, 800, 1000],
        noise=[0.01],
        config=list(range(50)),
        seed=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    )
