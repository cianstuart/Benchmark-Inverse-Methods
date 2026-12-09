"""
General benchmark for inverse solvers.

Every method is run on the same fixed set of test samples.
Run the benchmark for a method of choice.
    OMP_NUM_THREADS=1 python solver_comparison/benchmark.py --methods {choose method} --jobs 4

Only plot the results of the current .csv.
    python solver_comparison/benchmark.py --plot-only

Results are saved in one big .csv file for all methods.

A method can be added by implementing a `solve(obs, model, seed, sigma)` method that
returns the estimated parameters, and add it to METHODS.
The method must call `model.forward(theta)` for every forward solver as we want to count the forward solver calls.
Neural networks dont call the forward solver for inference, so they are not counted in the number of forward solver calls.
Their training calls and time is counted seperately in its own benchmark.
"""

#
"IMPORTS"
#
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker
import argparse
import time
from pathlib import Path
from joblib import Parallel, delayed

# plots and data analysis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from itertools import permutations
from skimage.metrics import structural_similarity as ssim

# import solvers here
import parameters as params
from forward_model.forward_solver import ForwardSolver
from MCMC_MH.MCMC_solver import MCMC_Solver

#
"DEFINE BENCHMARK SETTINGS"
#
NOISE_STD = 0.01
N_SAMPLES = 300
SUCCESS_GAP = -10.0  # LL_GAP > SUCCESS_GAP is considered a success

# paths
FILE_DIR = Path(__file__).resolve().parent
RESULT_CSV_PATH = FILE_DIR / "data" / "benchmark_results.csv"
SUMMARY_CSV_PATH = FILE_DIR / "data" / "benchmark_summary.csv"
FIGURES_PATH = FILE_DIR / "figures"

# parameter bounds
S,D = params.N_SOURCE, params.SOURCE_DIM # number of sources and source dimension
LOWER_BOUNDS = np.tile([0.0, 0.0, 0.05, 0.0], S)
UPPER_BOUNDS = np.tile([1.0, 1.0, 1.0, 1.0], S)

# benchmark sets
PARAM_NAMES = ["x", "y", "sigma", "A"] # for per-parameter error
KEY_COLS = ["method", "n_samples", "seed"] # determine unique rows

#
"METHODS (append new methods here)"
#
class MCMC_MH_Method:
    # MCMC Metropolis-Hastings method
    def __init__(self, n_chains=8, n_iter=10000, beta_min=0.001, swap_freq=10):
        self.n_chains, self.n_iter, self.beta_min, self.swap_freq = n_chains, n_iter, beta_min, swap_freq

    def solve(self, obs, model, seed, sigma):
        solver = MCMC_Solver(model, obs, n_chains=self.n_chains, n_iter=self.n_iter,
                             beta_min=self.beta_min, swap_freq=self.swap_freq, seed=seed)
        solver.model = model   # count forward solver calls
        result = solver.sample(obs, n_iter=self.n_iter, burn_in = self.n_iter//2, thin=1, swap_freq=self.swap_freq)
        theta_est = result.samples[int(np.argmax(result.log_likelihoods))]  # take the sample with the highest log-likelihood ~ MAP
        return theta_est

# Set of methods to benchmark "Name": (Class, Settings)
METHODS = {
    "MCMC_MH_8ch_10k": (MCMC_MH_Method, dict(n_chains=8, n_iter=10000, beta_min=0.001, swap_freq=10)),
    "MCMC_MH_12ch_10k": (MCMC_MH_Method, dict(n_chains=12, n_iter=10000, beta_min=0.0001, swap_freq=10)),
    "MCMC_MH_test": (MCMC_MH_Method, dict(n_chains=4, n_iter=500, beta_min=0.01, swap_freq=10)),
}

#
"HELPER FUNCTIONS and SAMPLE GENERATION"
#
class CountingForwardSolver:
    # Wraps the forward model and counts how often forward() is called
    def __init__(self, model):  
        self.model, self.n_calls = model, 0

    def forward(self, theta):
        self.n_calls += 1
        return self.model.forward(theta)

def generate_observation(index, model, noise):
    # Generates a reproducible set of {true parameters, clean observation, noisy observation} for a given index
    rng = np.random.default_rng(1500 + index) 
    true = rng.uniform(low=LOWER_BOUNDS, high=UPPER_BOUNDS, size=(S, D))  # true parameters of size (S, D)
    clean_obs = model.forward(true.reshape(-1))  # clean observation with flattened parameters

    rng_noise = np.random.default_rng(15000 + index)  
    noisy_obs = clean_obs + rng_noise.normal(0.0, noise, size=clean_obs.shape)
    return true, clean_obs, noisy_obs

def match_sources(src, ref):
    # Match the estimated sources (src) to the reference sources (ref) using permutations
    best = min(permutations(range(len(src))),
               key=lambda p: np.sum((src[list(p)] - ref) ** 2))
    return src[list(best)]

def evaluate_estimation(theta_hat, true, clean, obs, model, sigma):
    # Calculate statistics. Theta_hat is flattened while true is (S, D) so needs a reshape.
    loglik_true = -0.5 * np.sum((obs - model.forward(true.reshape(-1)))**2) / sigma**2
    loglik_hat = -0.5 * np.sum((obs - model.forward(theta_hat))**2) / sigma**2

    field_hat = model.forward(theta_hat)
    matched_hat = match_sources(theta_hat.reshape(S, D), true)
    error = matched_hat - true

    # Define a row for the results DataFrame
    row = {
        "logL_true": float(loglik_true),
        "logL_hat": float(loglik_hat),
        "ll_gap": float(loglik_hat - loglik_true),
        "success": int(loglik_hat - loglik_true > SUCCESS_GAP),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "field_rmse": float(np.sqrt(np.mean((field_hat - clean)**2))),
        "field_ssim": float(ssim(clean, field_hat, data_range=clean.max() - clean.min())), # compare to the clean field
    }
    # Add RMSE for x,y,sigma,A to see which type of parameter is harder to estimate
    row.update({
        f"rmse_{name_parameter}": float(np.sqrt(np.mean(error[:, j]**2))) for j, name_parameter in enumerate(PARAM_NAMES)
    })
    # Add all estimated parameters in case we want to analyze them later
    row.update({
        f"theta_hat_{i}": float(value) for i, value in enumerate(theta_hat)
    })
    return row