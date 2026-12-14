import itertools
import os
from pathlib import Path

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

PSO_OPTIONS = {
    "clerc_kennedy":   {"c1": 1.4962, "c2": 1.4962, "w": 0.7298},
    "jiang":           {"c1": 1.7,    "c2": 1.7,    "w": 0.715},
    "carlisle_dozier": {"c1": 2.041,  "c2": 0.948,  "w": 0.729},
}

if FULL:
    GRID = dict(
        n_particles=[10, 20, 50, 100, 200],
        n_iterations=[100, 200, 500, 1000, 2000],
        noise=[0.01],
        options=list(PSO_OPTIONS),
        config=list(range(50)),
        seed=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    )
else:
    GRID = dict(
        n_particles=[10, 50],
        n_iterations=[100, 400],
        noise=[0.01],
        options=["clerc_kennedy", "jiang"],
        config=list(range(5)),
        seed=[0, 1],
    )

KEY_COLS = ["n_particles", "n_iterations", "noise", "options", "config", "seed"]

# Store results as csv files in a data subfolder.
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
tag = "" if FULL else "_temp"
CSV_PATH = DATA_DIR / f"pso_test1_results{tag}.csv"
SUMMARY_PATH = DATA_DIR / f"pso_test1_summary{tag}.csv"

SUCCESS_CRITERIA_GAP = -10.0 # We consider a run successful if the gap > -10.0, this will be uses to calculate the succes rate of each hyperparameter combination.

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
    # unpack
    n_particles, n_iterations = spec["n_particles"], spec["n_iterations"]
    noise, options, config, seed = spec["noise"], PSO_OPTIONS[spec["options"]], spec["config"], spec["seed"]
    sigma = max(noise, 0.01)                      # likelihood sigma used by the solver

    # construct the true sources and the solver
    true_sources = make_sources(config)
    solver = PSO_Solver(params, n_particles=n_particles, n_iterations=n_iterations, noise_std=sigma, options=options, seed=2026 * seed + config)

    # generate the observed field with noise, using a fixed random seed for reproducibility
    clean_field = solver.model.forward(true_sources.reshape(-1))
    obs_rng = np.random.default_rng(10_000 + config)   # same noise
    obs_field = clean_field + obs_rng.normal(0.0, noise, size=clean_field.shape)

    # solve 
    result = solver.optimize(obs_field)

    # analyze: calls, SSIM, RMSE, and logL gap
    n_calls = result.n_calls

    best_sources = result.best_position
    best_field = solver.model.forward(best_sources)
    score = ssim(best_field, clean_field, data_range=clean_field.max() - clean_field.min()) # compare with clean field

    best_sources = best_sources.reshape(params.N_SOURCE, params.SOURCE_DIM)
    matched_sources = match_sources(best_sources, true_sources)
    rmse = float(np.sqrt(np.mean((matched_sources - true_sources) ** 2)))

    max_ll = float(result.best_log_likelihood)
    true_ll = float(-1*solver.cost_function(true_sources.reshape(-1), obs_field))
    true_ll_gap = max_ll - true_ll

    row = {
        **{k: spec[k] for k in KEY_COLS},
        "solver_calls": n_calls,
        "ssim": float(score),
        "rmse_sources": rmse,
        "max_loglik": max_ll,
        "true_ll": true_ll,
        "ll_gap": true_ll_gap,
    }
    return row

def run_sweep(csv_path=CSV_PATH):
    specs = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]

    # check for existing runs
    done = set()
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        done = set(map(tuple, old[KEY_COLS].itertuples(index=False, name=None)))
    todo = [s for s in specs if tuple(s[k] for k in KEY_COLS) not in done]
    print(f"{len(specs)} runs in grid, {len(done)} done, {len(todo)} to do, {N_JOBS} workers")

    # run the sweep in parallel
    gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(delayed(run_single)(s) for s in todo)
    for i, row in enumerate(gen, 1):
        pd.DataFrame([row]).to_csv(csv_path, mode="a", index=False,
                                   header=not csv_path.exists())
        print(f"[{i}/{len(todo)}] Particles: {row['n_particles']}, Iterations: {row['n_iterations']}," 
            f"Noise: {row['noise']}, Options: {row['options']}," 
            f"Config: {row['config']}, Seed: {row['seed']},"
            f"Calls: {row['solver_calls']}, SSIM: {row['ssim']:.4f}," 
            f"RMSE: {row['rmse_sources']:.4f} Gap: {row['ll_gap']:.4f},")
        
    return pd.read_csv(csv_path)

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

def summarise(df):
    group = ["noise", "n_particles", "n_iterations", "options"]
    df = df.assign(success=df["ll_gap"] > SUCCESS_CRITERIA_GAP)

    seed_spread = (df.groupby(group + ["config"])["max_loglik"].std().groupby(group).mean().rename("loglik_seed_std"))

    summary = (df.groupby(group).agg(
        calls=("solver_calls", "mean"),

        ssim=("ssim", "median"), ssim_q25=("ssim", q25), ssim_q75=("ssim", q75),
        rmse=("rmse_sources", "median"), rmse_q25=("rmse_sources", q25), rmse_q75=("rmse_sources", q75),
        ll_gap=("ll_gap", "median"), ll_gap_q25=("ll_gap", q25), ll_gap_q75=("ll_gap", q75),

        true_ll=("true_ll", "mean"),
        success_rate=("success", "mean"),
        n_runs=("success", "size"),
        n_success=("success", "sum")).join(seed_spread).reset_index())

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
    assert np.isfinite(df[["ssim", "rmse_sources", "max_loglik", "true_ll", "ll_gap"]].to_numpy()).all()