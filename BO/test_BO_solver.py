from itertools import permutations

import numpy as np
import pytest
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

import parameters as params
from forward_model.forward_solver import ForwardSolver
from BO.BO_solver import BO_solver

# OMP_NUM_THREADS=1 python -m pytest -s BO/test_BO_solver.py

N_ITER = 300
LOWER = np.array([0.0, 0.0, 0.05, 0.0] * params.N_SOURCE)
UPPER = np.array([1.0, 1.0, 1.0, 1.0] * params.N_SOURCE)

def test_BO():
    rng = np.random.default_rng(2005)
    sources = rng.uniform(low=[0.0, 0.0, 0.05, 0.0], high=[1.0, 1.0, 1.0, 1.0],
                      size=(params.N_SOURCE, params.SOURCE_DIM))
    clean_field = ForwardSolver(params).forward(sources.reshape(-1)) #flatten the
    model = ForwardSolver(params)

    # test the solver with and without observation noise
    for observation_noise_std in [0.01]:  # [0.0, 0.01]
        observed_field = clean_field + rng.normal(
            loc=0.0,
            scale=observation_noise_std,
            size=clean_field.shape,
        )
        sigma = max(observation_noise_std, 0.01)

        for surrogate in ["pca"]: # ["scalar", "pca"]
            print(f"Testing BO solver with configuration: {surrogate}")
            solver = BO_solver(LOWER, UPPER, surrogate=surrogate, n_iter = N_ITER, seed=456)
            best_theta = solver.solve(observed_field, model, sigma=sigma)

            best_sources = best_theta.reshape(params.N_SOURCE, params.SOURCE_DIM)
            best_field = solver.model.forward(best_sources.reshape(-1))
            true_sources = sources.reshape(params.N_SOURCE, params.SOURCE_DIM)

            # sources may be in different order
            matched = min((best_sources[list(p)] for p in permutations(range(len(best_sources)))),
                  key=lambda e: np.sum((e - true_sources)**2))

            loglik_best = -0.5 * ((best_field - observed_field)**2).sum() / sigma**2
            loglik_true = -0.5 * ((clean_field - observed_field)**2).sum() / sigma**2

            rmse = np.sqrt(np.mean((matched - true_sources)**2))

            print("Forward calls:", solver.n_calls, " restarts:", solver.n_restarts)
            print("Log-likelihood best / true:", loglik_best, "/", loglik_true)
            print("RMSE sources:", rmse)
            print("True sources:\n", true_sources)
            print("Matched sources:\n", matched)
            if surrogate == "pca":
                print("PCA components used (first, last):", solver.pca_log[0], solver.pca_log[-1])

            # Plot observed vs best field
            vmin = min(observed_field.min(), best_field.min())
            vmax = max(observed_field.max(), best_field.max())
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
            panels = [
                (axes[0], observed_field, true_sources, f"Observed field (noise std {observation_noise_std})"),
                (axes[1], best_field, best_sources, f"Best BO field ({surrogate})"),
            ]
            for ax, field, src, title in panels:
                im = ax.imshow(field, origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax)
                ax.scatter(src[:, 0], src[:, 1], c="red", marker="x")
                ax.set_title(title)
            fig.colorbar(im, ax=axes)
            fig.savefig(f"bo_test_{surrogate}_noise{observation_noise_std}.png", dpi=100)
            plt.close(fig)

            # Checks: the solver ran, respected the bounds and its bookkeeping is consistent
            assert np.all(np.isfinite(best_theta))
            assert np.all(best_theta >= LOWER - 1e-9) and np.all(best_theta <= UPPER + 1e-9)
            assert len(solver.history) == N_ITER
            assert solver.n_calls == solver.history[-1][0]
            # The returned point is the best one the solver found
            assert np.isclose(loglik_best, solver.history[-1][1], rtol=1e-6)