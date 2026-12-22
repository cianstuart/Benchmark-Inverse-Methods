import itertools
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from joblib import Parallel, delayed
from skimage.metrics import structural_similarity as ssim

import parameters as params
from forward_model.forward_solver import ForwardSolver
from BO.BO_solver import BO_solver

# Test run: "BO_JOBS=4 OMP_NUM_THREADS=1 python -m pytest -s -q BO/BO_benchmark.py"
# Full run: "BO_FULL=1 BO_JOBS=4 OMP_NUM_THREADS=1 python -m pytest -s -q BO/BO_benchmark.py"
# Optionally inside tmux ("tmux new -s bo"); monitor with "top" and "free -h".

FULL = os.environ.get("BO_FULL") == "1"
N_JOBS = int(os.environ.get("BO_JOBS", max(1, (os.cpu_count() or 2) - 1)))

# Iteration counts are not separate runs: one run with the largest n_iter is read
# out at every checkpoint 

if FULL:
    GRID = dict(
        surrogate=["scalar", "pca"],
        batch_size=[1,4],                 # No. of points proposed per iteration (8 dropped due to runtime)
        n_init=[24],                        # No. of initial points to evaluate is 2x the number of params (TuRBO paper)
        noise=[0.01],
        config=list(range(20)),
        seed=[0,1,2],
    )
    N_ITER_CHECKPOINTS = [25,50,100,150,200]
else:
    GRID = dict(
        surrogate=["scalar", "pca"],
        batch_size=[1,4,8],
        n_init=[24],
        noise=[0.01],
        config=list(range(2)),
        seed=[0],
    )
    N_ITER_CHECKPOINTS = [5, 10]    

# What defines a run
RUN_COLS = ["surrogate", "batch_size", "n_init", "noise", "config", "seed"]  
KEY_COLS = RUN_COLS + ["n_iter"]

# Pathing
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
tag = "" if FULL else "_temp"
CSV_PATH = DATA_DIR / f"bo_test1_results{tag}.csv"
SUMMARY_PATH = DATA_DIR / f"bo_test1_summary{tag}.csv"

# Some thingies
SUCCESS_CRITERIA_GAP = -10.0

LOWER = np.array([0.0, 0.0, 0.05, 0.0] * params.N_SOURCE)
UPPER = np.array([1.0, 1.0, 1.0, 1.0] * params.N_SOURCE)

def match_sources(src, ref):
    """Reorder the sources in `src` (S, D) to best match `ref` (S, D)."""
    best = min(permutations(range(len(src))),
               key=lambda p: np.sum((src[list(p)] - ref) ** 2))
    return src[list(best)]

def make_sources(config):
    rng = np.random.default_rng(2005 + config)
    return rng.uniform(low=[0.0, 0.0, 0.05, 0.0], high=[1.0, 1.0, 1.0, 1.0],
                       size=(params.N_SOURCE, params.SOURCE_DIM))

def run_single(spec):
    """Run a single BO benchmark with the given hyperparameter spec."""
    surrogate, batch_size, n_init, = spec["surrogate"], spec["batch_size"], spec["n_init"]
    noise, config, seed = spec["noise"], spec["config"], spec["seed"]
    sigma = max(noise, 0.01)                      # likelihood sigma used by the solver

    model = ForwardSolver(params)
    true_sources = make_sources(config)

    # generate the observed field with noise, using a fixed random seed for reproducibility
    clean_field = model.forward(true_sources.reshape(-1))
    obs_rng = np.random.default_rng(10_000 + config)   
    obs_field = clean_field + obs_rng.normal(0.0, noise, size=clean_field.shape)

    # helper function for loglik
    def loglik(theta):
        return float(-0.5 * np.sum((obs_field - model.forward(theta)) ** 2) / sigma ** 2)

    true_ll = loglik(true_sources.reshape(-1))

    # Run with the largest number of iterations
    solver = BO_solver(LOWER, UPPER, surrogate=surrogate, 
                    n_iter=max(N_ITER_CHECKPOINTS),
                    n_init=n_init, batch_size=batch_size, seed=2027 * seed + config)
    solver.solve(obs_field, model, sigma=sigma)

    # Store the results at each checkpoint
    rows = []
    for n_iter in N_ITER_CHECKPOINTS:
        n_calls, max_ll, best_theta, elapsed, n_restarts = solver.history[n_iter - 1]

        best_field = model.forward(best_theta)
        score = ssim(best_field, clean_field, data_range=clean_field.max() - clean_field.min()) # compare with clean field
        matched = match_sources(best_theta.reshape(params.N_SOURCE, params.SOURCE_DIM), true_sources)
        rmse = float(np.sqrt(np.mean((matched - true_sources) ** 2)))

        rows.append({
            **{k: spec[k] for k in RUN_COLS}, 
            "n_iter": n_iter,
            "solver_calls": n_calls,
            "solver_time": elapsed,
            "time_per_call": elapsed / n_calls if n_calls > 0 else np.nan,
            "n_restarts": n_restarts,
            "pca_components_median": (float(np.median([comp for comp,_ in solver.pca_log[:n_iter]])) if solver.pca_log else np.nan),
            "ssim": float(score),
            "rmse_sources": rmse,
            "max_loglik": max_ll,
            "true_loglik": true_ll,
            "loglik_gap": max_ll - true_ll,
        })

    return rows

def run_sweep(csv_path=CSV_PATH):
    """Run a sweep of BO benchmarks over the hyperparameter grid."""
    specs = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]

    # check for existing runs
    done = set()
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        counts = old.groupby(RUN_COLS).size()
        done = set(counts[counts >= len(N_ITER_CHECKPOINTS)].index)
    todo = [s for s in specs if tuple(s[k] for k in RUN_COLS) not in done]
    print(f"{len(specs)} runs in grid, {len(done)} done, {len(todo)} to do, {N_JOBS} workers")

    gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(run_single)(s) for s in todo)
    for i, rows in enumerate(gen, 1):
        pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
        last = rows[-1]
        print(f"[{i}/{len(todo)}] Surrogate: {last['surrogate']}, q: {last['batch_size']}, n_init: {last['n_init']}, "
              f"Noise: {last['noise']}, Config: {last['config']}, Seed: {last['seed']}, "
              f"Calls: {last['solver_calls']}, Time: {last['solver_time']:.0f}s, "
              f"SSIM: {last['ssim']:.4f}, RMSE: {last['rmse_sources']:.4f}, Gap: {last['loglik_gap']:.4f}")

    return pd.read_csv(csv_path)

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

def summarise(df):
    group = ["noise", "surrogate", "batch_size", "n_init", "n_iter"]
    df = df.assign(success=df["loglik_gap"] > SUCCESS_CRITERIA_GAP)

    seed_spread = (df.groupby(group + ["config"])["max_loglik"].std()
                     .groupby(group).mean().rename("loglik_seed_std"))   

    summary = (df.groupby(group).agg(
        calls=("solver_calls", "mean"),
        time=("solver_time", "median"), time_q25=("solver_time", q25), time_q75=("solver_time", q75),
        time_per_call=("time_per_call", "median"), time_per_call_q25=("time_per_call", q25), time_per_call_q75=("time_per_call", q75),

        ssim=("ssim", "median"), ssim_q25=("ssim", q25), ssim_q75=("ssim", q75),
        rmse=("rmse_sources", "median"), rmse_q25=("rmse_sources", q25), rmse_q75=("rmse_sources", q75),
        loglik_gap=("loglik_gap", "median"), loglik_gap_q25=("loglik_gap", q25), loglik_gap_q75=("loglik_gap", q75),

        pca_components=("pca_components_median", "median"),
        true_loglik=("true_loglik", "mean"),
        success_rate=("success", "mean"),
        n_runs=("success", "size"),
        n_success=("success", "sum")
    ).join(seed_spread)).reset_index()

    summary["success_ci_low"], summary["success_ci_high"] = wilson_ci(summary["n_success"], summary["n_runs"])
    return summary

@pytest.mark.slow
def test_hyperparameter_sweep():
    """Run a hyperparameter sweep and save results to CSV."""
    df = run_sweep()
    summary = summarise(df)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    summary.to_csv(SUMMARY_PATH, index=False)

    assert len(df) >= 1
    assert np.isfinite(df[["ssim", "rmse_sources", "max_loglik", "true_loglik", "loglik_gap"]].to_numpy()).all()
    