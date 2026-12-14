from unittest import result
from itertools import permutations

import numpy as np
import pytest
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

import parameters as params
from forward_model.forward_solver import ForwardSolver
from PSO.PSO_solver import PSO_Solver
from unittest.mock import patch

def test_PSO():
    rng = np.random.default_rng(2005)
    sources = rng.uniform(
        low=[0.0, 0.0, 0.05, 0.0],
        high=[1.0, 1.0, 1.0, 1.0],
        size=(params.N_SOURCE, params.SOURCE_DIM),
    )
    observed_field = ForwardSolver(params).forward(sources.reshape(-1)) #flatten the

    # test the solver with and without observation noise
    for observation_noise_std in [0.0, 0.01]:
        observed_field_noisy = observed_field + rng.normal(
            loc=0.0,
            scale=observation_noise_std,
            size=observed_field.shape,
        )

        solver = PSO_Solver(params, noise_std=0.01, seed=456)
        result = solver.optimize(observed_field_noisy)

        print("Forward solver calls during PSO optimization:", result.n_calls)
        print("Noise std:", observation_noise_std)
        print("Best cost:", result.best_cost)

        best_sources = result.best_position.reshape(params.N_SOURCE, params.SOURCE_DIM)
        true_sources = sources.reshape(params.N_SOURCE, params.SOURCE_DIM)

        # sources may be in different order
        matched = min((best_sources[list(p)] for p in permutations(range(len(best_sources)))),
              key=lambda e: np.sum((e - true_sources)**2))

        print("True sources:\n", true_sources)
        print("Matched sources:\n", matched)

        RMSE_SOURCES = np.sqrt(np.mean((matched - true_sources)**2))
        print("RMSE between true sources and best sample sources:", RMSE_SOURCES)

        best_field = solver.model.forward(best_sources.reshape(-1))
        vmin = min(observed_field.min(), best_field.min())
        vmax = max(observed_field.max(), best_field.max())

        figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

        plots = [
            (axes[0], observed_field, true_sources, "Observed field with noise_std: " + str(observation_noise_std), "True source locations"),
            (axes[1], best_field, best_sources, "Best-sample field", "Best-sample source locations"),
        ]

        for axis, field, source_locations, title, source_label in plots:
            image = axis.imshow(
                field,
                origin="lower",
                extent=(0, 1, 0, 1),
                cmap="inferno",
                interpolation="nearest",
                vmin=vmin,
                vmax=vmax,
            )

            axis.scatter(
                source_locations[:, 0],
                source_locations[:, 1],
                marker="x",
                color="cyan",
                label=source_label,
            )

            axis.set(
                title=title,
                xlabel="x",
                ylabel="y",
                xlim=(0, 1),
                ylim=(0, 1),
            )
            axis.legend()

    plt.show()