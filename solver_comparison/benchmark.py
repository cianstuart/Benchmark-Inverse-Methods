"""
General benchmark for inverse solvers.

Every method is run on the same fixed set of test samples.
Run the benchmark for method(s) of choice.
    BENCH_METHOD={method, methods} BENCH_SAMPLES={number of samples} BENCH_JOBS={number of jobs} BENCH_NOISE={noise level, levels} OMP_NUM_THREADS=1 python -m pytest -s -q solver_comparison/benchmark.py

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
import pytest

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
from BO.BO_solver import BO_solver

#
"DEFINE BENCHMARK SETTINGS"
#
NOISE_STD = 0.01
N_SAMPLES = 300
N_SEEDS = 10
SUCCESS_GAP = -10.0  # LL_GAP > SUCCESS_GAP is considered a success

# paths
FILE_DIR = Path(__file__).resolve().parent
DATA_DIR = FILE_DIR / "data"

# parameter bounds
S,D = params.N_SOURCE, params.SOURCE_DIM # number of sources and source dimension
LOWER_BOUNDS = np.array([0, 0, 0.05, 0] * params.N_SOURCE) 
UPPER_BOUNDS = np.array([1, 1, 1, 1] * params.N_SOURCE)

# benchmark sets
PARAM_NAMES = ["x", "y", "sigma", "A"] # for per-parameter error
KEY_COLS = ["method", "noise", "sample", "seed"] # determine unique configurations

#
"SEPERATE CSV FILES FOR TESTS AND METHODS"
#
def csv_path(test=False):
    tag = "_test" if test else ""
    return DATA_DIR / f"benchmark_results{tag}.csv", DATA_DIR / f"benchmark_summary{tag}.csv"
#
"METHODS (append new methods here)"
#
class MCMC_MH_Method:
    # MCMC Metropolis-Hastings method
    def __init__(self, n_chains=8, n_iter=10000, beta_min=0.001, swap_freq=10):
        self.n_chains, self.n_iter, self.beta_min, self.swap_freq = n_chains, n_iter, beta_min, swap_freq

    def solve(self, obs, model, seed, sigma):
        solver = MCMC_Solver(params, n_chains=self.n_chains, noise_std=sigma,
                             beta_min=self.beta_min, seed=seed)
        solver.model = model   # count forward solver calls
        result = solver.sample(obs, n_iter=self.n_iter, burn_in = self.n_iter//2, thin=1, swap_freq=self.swap_freq)
        theta_est = result.samples[int(np.argmax(result.log_likelihoods))]  # take the sample with the highest log-likelihood ~ MAP
        return theta_est

class BO_Method:
    # TuRBO bayesian optimization method
    def __init__(self, checkpoints, **settings):
        self.checkpoints = checkpoints
        self.settings = settings

    def solve(self, obs, model, seed, sigma):
        solver = BO_solver(LOWER_BOUNDS, UPPER_BOUNDS, n_iter=max(self.checkpoints.values()), **self.settings)
        solver.solve(obs, model, seed=seed, sigma=sigma)

        result = {}
        for label, iteration in self.checkpoints.items():
            calls, _, theta, elapsed, _ = solver.history[iteration-1]
            result[label] = (theta, elapsed, calls)
        return result
            
# Set of methods to benchmark "Name": (Class, Settings)
METHODS = {
    "MCMC_MH_8ch_10k": (MCMC_MH_Method, dict(n_chains=8, n_iter=10000, beta_min=0.001, swap_freq=10)),
    "MCMC_MH_12ch_20k": (MCMC_MH_Method, dict(n_chains=12, n_iter=20000, beta_min=0.0001, swap_freq=10)),
    "MCMC_MH_test": (MCMC_MH_Method, dict(n_chains=4, n_iter=500, beta_min=0.01, swap_freq=10)),
    "BO_PCA_q4_100it": (BO_Method, dict(checkpoints={"BO_PCA_q4_50it": 50, "BO_PCA_q4_100it": 100}, surrogate="pca", batch_size=4, n_init=24)),
    "BO_PCA_q4_test": (BO_Method, dict(checkpoints={"BO_PCA_q4_half_test": 2, "BO_PCA_q4_test": 4},surrogate="pca", batch_size=4, n_init=24)),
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
    true = rng.uniform(low=LOWER_BOUNDS, high=UPPER_BOUNDS, size=S * D).reshape(S, D)   # draw true parameters then reshape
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

#
"RUN A SINGLE SOLVER ON A SINGLE SAMPLE"
#
def run_single(method_name, index, noise, seed):
    sigma = max(noise, 0.01)  # make sure the solver doesn't use a sigma of 0.0, which would cause a divide by zero error in the log-likelihood
    
    raw_model = ForwardSolver(params)
    true, clean_obs, noisy_obs = generate_observation(index, raw_model, noise) # generate an observation for this index

    counting_model = CountingForwardSolver(raw_model)  # wrap the model to count forward calls
    row = {"method": method_name, "sample": index, "seed": seed, "noise": noise} # state the configuration of this run

    method_class, method_settings = METHODS[method_name]
    method_solver = method_class(**method_settings) # instantiate the solver with its settings

    # Run the solver with a try-except so that if it fails, we can still record the error and continue with the next sample
    try:
        start_time = time.perf_counter()
        result = method_solver.solve(noisy_obs, counting_model, seed= 1_000_000*seed + index, sigma=sigma)  # run the solver with different noise seed for each sample
        end_time = time.perf_counter()

        # BO methods uses checkpoints and returns a dict of results
        if not isinstance(result, dict):
            result = {method_name: (result, end_time - start_time, counting_model.n_calls)}

        # Make rows per checkpoint in case of BO
        rows = []
        for label, (theta_hat, solver_time, solver_calls) in result.items():
            checkpoint_row = {**row, "method": label, "solver_time": float(solver_time), "solver_calls": solver_calls}
            checkpoint_row.update(evaluate_estimation(np.asarray(theta_hat), true, clean_obs, noisy_obs, raw_model, sigma)) # evaluate the estimation and add to the row
            rows.append(checkpoint_row)
        return rows
    
    except Exception as exc:
        print(f"Run crashed: method={method_name} sample={index} seed={seed}: {exc!r}")
        # Use the same keys so the CSV columns stay aligned and add a NaN in case of error.
        nan_keys = (["solver_time", "solver_calls",
                     "logL_true", "logL_hat", "ll_gap", "rmse", "field_rmse", "field_ssim"]
                    + [f"rmse_{p}" for p in PARAM_NAMES]
                    + [f"theta_hat_{i}" for i in range(S * D)])
        row.update({k: np.nan for k in nan_keys})

    return [row]

#
"RUN THE BENCHMARK SWEEP"
#
def run_benchmark(methods, n_samples, n_seeds, noise, jobs, csv_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)  # create the data directory if it doesn't exist
    done = set()
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        done = set(map(tuple, old[KEY_COLS].itertuples(index=False, name=None)))

    # Collect the configurations that need to be run
    todo = [(m, nz, i, s) for m in methods for nz in noise for s in range(n_seeds) for i in range(n_samples)
            if (m, nz, i, s) not in done]
    print(f"{len(todo)} runs to do, {len(done)} already done, {jobs} workers")

    # Run the benchmark in parallel
    gen = Parallel(n_jobs=jobs, backend="loky",inner_max_num_threads=1, return_as="generator_unordered")(
        delayed(run_single)(m, i, nz, s) for m, nz, i, s in todo)
    # Save the results to the CSV file as they come in
    for k, rows in enumerate(gen, 1):
        row = rows[-1] # take the last checkpoint row for printing, but save all rows to CSV
        pd.DataFrame(rows).to_csv(csv_path, mode="a", index=False,header=not csv_path.exists())
        print(f"[{k}/{len(todo)}] method={row['method']} sample={row['sample']} "
              f"noise={row['noise']:.3f} seed={row['seed']} "
              f"solver_calls={row.get('solver_calls', 'N/A')} "
              f"rmse={row.get('rmse', float('nan')):.4f} "
              f"ll_gap={row.get('ll_gap', float('nan')):.1f}")

#
"SUMMARY"
#
# We want to show the spread of the metric across runs using IQR. The certainty of the success rate is shown using the Wilson score interval, which stays inside [0, 1] even at k=0 or k=n.
def wilson_ci(k, n, z=1.96):
    "Wilson score interval for a proportion k/n. Stays inside [0, 1], also at k=0 or k=n."
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def q25(x): return x.quantile(0.25)
def q75(x): return x.quantile(0.75)

METRICS = ["ll_gap", "rmse", "field_rmse", "field_ssim",
           "rmse_x", "rmse_y", "rmse_sigma", "rmse_A"]

def summarise(df, success_gap=SUCCESS_GAP):
    group = ["noise", "method"]

    # Check for crashed runs
    df = df.assign(
        success=(df["ll_gap"] > success_gap).astype(int),
        failed=df["ll_gap"].isna()
    )

    # Group by noise and method, and calculate summary statistics
    g = df.groupby(group)

    summary = g.agg(
        n_runs=("success", "size"),      # total runs in the group
        n_success=("success", "sum"),    # runs with gap > SUCCESS_GAP
        n_failed=("failed", "sum"),      # runs that crashed
        calls=("solver_calls", "mean"),   # average number of forward solver calls
        time=("solver_time", "median"),     # median solver time
    )

    # Calculate median and IQR for each metric
    for metric in METRICS:
        summary[metric] = g[metric].median()
        summary[f"{metric}_q25"] = g[metric].agg(q25)
        summary[f"{metric}_q75"] = g[metric].agg(q75)

    # Calculate Wilson score interval for success rate
    summary["success_rate"] = summary["n_success"] / summary["n_runs"]
    summary["success_ci_low"], summary["success_ci_high"] = wilson_ci(summary["n_success"], summary["n_runs"])

    return summary.reset_index() # reset index to turn the groupby keys into columns

#
"PYTEST"
#
@pytest.mark.slow
def test_benchmark():
    # Settings via environment variables
    methods = os.environ.get("BENCH_METHOD", "MCMC_MH_test").split(",")
    jobs = int(os.environ.get("BENCH_JOBS", 4))
    n_samples = int(os.environ.get("BENCH_SAMPLES", N_SAMPLES))
    n_seeds = int(os.environ.get("BENCH_SEEDS", N_SEEDS))
    noise = [float(x) for x in os.environ.get("BENCH_NOISE", str(NOISE_STD)).split(",")]

    # Check if tests are run and adjust the CSV paths accordingly
    is_test =[m.endswith("_test") for m in methods]
    if any(is_test) and not all(is_test):
        raise ValueError("All methods must be test methods or none. Do not mix test and non-test methods.")
    result_csv_path, summary_csv_path = csv_path(test=any(is_test))

    # Run the benchmark
    run_benchmark(methods, n_samples, n_seeds, noise, jobs, result_csv_path)

    summary = summarise(pd.read_csv(result_csv_path))
    summary.to_csv(summary_csv_path, index=False)
    print(summary[["method", "n_runs", "n_failed", "success_rate", "rmse", "calls"]].to_string(index=False))

    print(f"Summary saved to {summary_csv_path}")

    assert (summary["n_failed"] == 0).all() 

