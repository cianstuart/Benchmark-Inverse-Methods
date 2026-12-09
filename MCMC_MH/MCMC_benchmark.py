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
from MCMC_MH.MCMC_solver import MCMC_Solver

# Do a test run with "MCMC_JOBS=12 OMP_NUM_THREADS=1 python -m pytest -s -q MCMC_MH/MCMC_benchmark.py"
# Do a full run with "MCMC_FULL=1 MCMC_JOBS=12 OMP_NUM_THREADS=1 python -m pytest -s -q MCMC_MH/MCMC_benchmark.py"
# and optionally open a tmux window: "tmux new -s mcmc", monitor CPU usage with "top" and check memory usage with "free -h".


# Test if the code works on a small grid if FULL=False, else run a full hyperparameter sweep and save results to CSV.
FULL = os.environ.get("MCMC_FULL") == "1"
# Parallel jobs: use all but one CPU by default, or the value of MCMC_JOBS if set in the environment.
N_JOBS = int(os.environ.get("MCMC_JOBS", max(1, (os.cpu_count() or 2) - 1)))

if FULL:
    GRID = dict(
        n_chains=[1, 2, 4, 8, 12],
        n_iter=[1000, 2500, 5000, 10000, 20000],
        beta_min=[1e-4, 1e-3, 1e-2],
        noise=[0.01],
        config=list(range(10)),
        seed=[0, 1, 2, 3],
    )
else:
    GRID = dict(n_chains=[1, 4], n_iter=[500], beta_min=[1e-4, 1e-2],
                noise=[0.01], config=[0, 1], seed=[0, 1])

KEY_COLS = ["n_chains", "n_iter", "beta_min", "noise", "config", "seed"]

# Store results as csv files in a data subfolder.
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
tag = "" if FULL else "_temp"
CSV_PATH = DATA_DIR / f"mcmc_test1_results{tag}.csv"
SUMMARY_PATH = DATA_DIR / f"mcmc_test1_summary{tag}.csv"

THIN, SWAP_FREQ = 1, 10 # Disregard thinning due low iteration runs
SUCCESS_CRITERIA_GAP = -10.0 # We consider a run successful if the gap > -10.0, this will be uses to calculate the succes rate of each hyperparameter combination.


def match_sources(src, ref):
    """Reorder the sources in `src` (S, D) to best match `ref` (S, D)."""
    best = min(permutations(range(len(src))),
               key=lambda p: np.sum((src[list(p)] - ref) ** 2))
    return src[list(best)]


def make_sources(config):
    rng = np.random.default_rng(42 + config)
    return rng.uniform(low=[0.0, 0.0, 0.05, 0.0], high=[1.0, 1.0, 1.0, 1.0],
                       size=(params.N_SOURCE, params.SOURCE_DIM))


def run_single(spec):
    n_chains, n_iter = spec["n_chains"], spec["n_iter"]
    beta_min = spec["beta_min"]
    noise, config, seed = spec["noise"], spec["config"], spec["seed"]
    sigma = max(noise, 0.01)                      # likelihood sigma used by the solver

    true_sources = make_sources(config)
    solver = MCMC_Solver(params, n_chains=n_chains, noise_std=sigma,
                         beta_min=beta_min, seed=1000 * seed + config)

    # Generate the observed field with noise, using a fixed random seed for reproducibility
    clean_field = solver.model.forward(true_sources.reshape(-1))
    obs_rng = np.random.default_rng(10_000 + config)   # same noise realisation per problem
    obs_field = clean_field + obs_rng.normal(0.0, noise, size=clean_field.shape)

    # Count the number of calls to the forward solver 
    with patch.object(solver.model, "forward", wraps=solver.model.forward) as fwd:
        res = solver.sample(obs_field, n_iter=n_iter, burn_in=n_iter // 2,
                            thin=THIN, swap_freq=SWAP_FREQ)
        n_calls = fwd.call_count

    # Analyze best_sample
    idx_best = int(np.argmax(res.log_likelihoods))
    best_sample = res.samples[idx_best]
    best_field = solver.model.forward(best_sample)      
    score = ssim(clean_field, best_field, data_range=clean_field.max() - clean_field.min()) # compare to the clean field, not the noisy observation

    S, D = params.N_SOURCE, params.SOURCE_DIM
    best_sources = best_sample.reshape(S, D)
    matched_best = match_sources(best_sources, true_sources)
    rmse = float(np.sqrt(np.mean((matched_best - true_sources) ** 2)))

    # Check the converge of logL by checking the gap between max logL and true logL 
    max_ll = float(res.log_likelihoods[idx_best])
    true_ll = float(solver.log_likelihood(true_sources.reshape(-1), obs_field))
    true_ll_gap = max_ll - true_ll

    row = {
        **{k: spec[k] for k in KEY_COLS},
        "solver_calls": n_calls,
        "ssim": float(score),
        "rmse_sources": rmse,
        "max_loglik": max_ll,
        "true_ll": true_ll,
        "ll_gap": true_ll_gap,
        "final_loglik": float(res.log_likelihoods[-1]),
        "acc_rate_beta1": float(res.acceptance_rates[0]),
        "acc_rate_min": float(res.acceptance_rates.min()),
        "swap_rate": float(res.swap_rate),
    }
    return row


def run_sweep(csv_path=CSV_PATH):
    specs = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]

    done = set()
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        done = set(map(tuple, old[KEY_COLS].itertuples(index=False, name=None)))
    todo = [s for s in specs if tuple(s[k] for k in KEY_COLS) not in done]
    print(f"{len(specs)} runs in grid, {len(done)} done, {len(todo)} to do, {N_JOBS} workers")

    gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
        delayed(run_single)(s) for s in todo)
    for i, row in enumerate(gen, 1):
        pd.DataFrame([row]).to_csv(csv_path, mode="a", index=False,
                                   header=not csv_path.exists())
        print(f"[{i}/{len(todo)}] chains={row['n_chains']:2d} iters={row['n_iter']:5d} "
                f"bmin={row['beta_min']:g} cfg={row['config']} seed={row['seed']} "
                f"calls={row['solver_calls']} ssim={row['ssim']:.3f} "
                f"rmse={row['rmse_sources']:.4f} llgap={row['ll_gap']:.1f}")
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
    group = ["noise", "n_chains", "n_iter", "beta_min"]
    df = df.assign(success=df["ll_gap"] > SUCCESS_CRITERIA_GAP)

    seed_spread = (df.groupby(group + ["config"])["max_loglik"].std()
                     .groupby(group).mean().rename("loglik_seed_std"))
    
    summary = (df.groupby(group)
                 .agg(calls=("solver_calls", "mean"),
                      
                      ssim=("ssim", "median"), ssim_q25=("ssim", q25), ssim_q75=("ssim", q75), 
                      rmse=("rmse_sources", "median"), rmse_q25=("rmse_sources", q25), rmse_q75=("rmse_sources", q75),
                      ll_gap=("ll_gap", "median"), ll_gap_q25=("ll_gap", q25), ll_gap_q75=("ll_gap", q75),
                      
                      true_ll=("true_ll", "mean"),
                      success_rate=("success", "mean"),
                      n_runs=("success", "size"),      # total runs in the group
                      n_success=("success", "sum"),    # runs with gap > -10
                      acc_b1=("acc_rate_beta1", "mean"),
                      swap=("swap_rate", "mean"))
                 .join(seed_spread)
                 .reset_index())

    # Wilson interval assumes independent runs. We uses different seeds on the same configs
    # so runs are not independent. In reality, the interval is likely wider.
    summary["success_ci_low"], summary["success_ci_high"] = wilson_ci(summary["n_success"], summary["n_runs"])
    return summary


@pytest.mark.slow
def test_hyperparameter_sweep():
    df = run_sweep()
    summary = summarise(df)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    summary.to_csv(SUMMARY_PATH, index=False)


    assert len(df) >= 1
    assert np.isfinite(df[["ssim", "rmse_sources", "max_loglik", "true_ll", "ll_gap"]].to_numpy()).all()