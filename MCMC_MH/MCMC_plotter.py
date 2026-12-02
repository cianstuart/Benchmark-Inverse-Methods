"""
Plot MCMC summary metrics.

Encoding:
  - Colour: number of chains (n_chains)
  - X-axis: n_iter
  - Y-axis: metric value
Creates three PNG files per noise level:
  1. SSIM vs iterations (with ±1 SD error bars)
  2. Source RMSE vs iterations (with ±1 SD error bars)
  3. Log-likelihood gap vs iterations


    python plot_mcmc_summary.py path/to/mcmc_test1_summary.csv --outdir figures
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BETA_MIN_TO_PLOT = 0.001

def plot_metric(data, metric, ylabel, title, output_path, error_col=None):
    """Plot one metric, using colour to distinguish the number of chains."""

    # Determine the unique number of chains and assign a colour to each
    chains = sorted(data["n_chains"].unique())

    cmap = plt.get_cmap("tab10")
    chain_colours = {
        chain: cmap(i % 10) for i, chain in enumerate(chains)
    }

    fig, ax = plt.subplots(figsize=(9, 6))

    
    for chain in chains:
        # Select the subset of data for this number of chains and sort by n_iter
        subset = data[
            data["n_chains"] == chain
        ].sort_values("n_iter")

        if subset.empty:
            continue

        x = subset["n_iter"].to_numpy()
        y = subset[metric].to_numpy()
        colour = chain_colours[chain]

        # Add error bars if the error column is provided and exists in the DataFrame
        if error_col and error_col in subset.columns:
            yerr = subset[error_col].fillna(0).to_numpy()

            ax.errorbar(
                x, y, yerr=yerr,
                color=colour,
                linestyle="-",
                marker="o",
                linewidth=1.8,
                markersize=6,
                capsize=3,
                elinewidth=1,
            )
        else:
            ax.plot(
                x, y,
                color=colour,
                linestyle="-",
                marker="o",
                linewidth=1.8,
                markersize=6,
            )

    ax.set_xscale("log")
    ax.set_xticks(sorted(data["n_iter"].unique()))
    ax.set_xticklabels([str(v) for v in sorted(data["n_iter"].unique())])

    ax.set_xlabel("Number of iterations")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.3)

    # Legend only for number of chains.
    chain_handles = [
        Line2D(
            [0], [0],
            color=chain_colours[c],
            lw=2,
            marker="o",
            label=f"{c} chain(s)"
        )
        for c in chains
    ]

    ax.legend(
        handles=chain_handles,
        title="Number of chains",
        loc="best",
        frameon=True
    )

    # Zoom y-axis to focus on chains other than chain=1 as this chain distorts
    zoom_df = data[data["n_chains"] != 1]

    if not zoom_df.empty:
        if error_col and error_col in zoom_df.columns:
            lower = (zoom_df[metric] - zoom_df[error_col].fillna(0)).min()
            upper = (zoom_df[metric] + zoom_df[error_col].fillna(0)).max()
        else:
            lower = zoom_df[metric].min()
            upper = zoom_df[metric].max()

        # Add 10% padding
        padding = (upper - lower) * 0.1

        ax.set_ylim(lower - padding, upper + padding)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    # Parser to store plot pngs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default="data/mcmc_test1_summary.csv",
        help="Path to the summary CSV (default: data/mcmc_test1_summary.csv)",
    )
    parser.add_argument(
        "--outdir",
        default="figures",
        help="Directory for generated plots (default: figures)",
    )
    args = parser.parse_args()

    # Data paths
    csv_path = Path(args.csv)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only look at the results with a specified beta_min value for readability.
    df = pd.read_csv(csv_path)
    df = df[np.isclose(df["beta_min"], BETA_MIN_TO_PLOT)].copy()
    if df.empty:
        raise ValueError(f"No results found for beta_min={BETA_MIN_TO_PLOT}")

    # Check that the required columns are present in the DataFrame
    required = {
        "n_chains", "n_iter", "beta_min",
        "ssim", "rmse", "ll_gap",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # The supplied summary already has one row per hyperparameter combination but agg combines duplicates if present.
    agg = {
        "ssim": "mean",
        "rmse": "mean",
        "ll_gap": "mean",
    }
    if "ssim_sd" in df.columns:
        agg["ssim_sd"] = "mean"
    if "rmse_sd" in df.columns:
        agg["rmse_sd"] = "mean"

    group_cols = ["noise", "n_chains", "beta_min", "n_iter"]
    if "noise" not in df.columns:
        group_cols = ["n_chains", "beta_min", "n_iter"]

    df = df.groupby(group_cols, as_index=False).agg(agg)

    # Make separate sets of figures if the CSV contains multiple noise levels.
    noise_levels = sorted(df["noise"].unique()) if "noise" in df.columns else [None]

    for noise in noise_levels:
        subset = df if noise is None else df[df["noise"] == noise]
        noise_tag = "" if noise is None else f"_noise_{noise:g}"

        plot_metric(
            subset, "ssim", "Mean SSIM",
            f"SSIM vs iterations{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"ssim_vs_iterations{noise_tag}.png",
            error_col="ssim_sd",
        )
        plot_metric(
            subset, "rmse", "Mean source RMSE",
            f"Source RMSE vs iterations{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"rmse_vs_iterations{noise_tag}.png",
            error_col="rmse_sd",
        )
        plot_metric(
            subset, "ll_gap", "Mean log-likelihood gap",
            f"Log-likelihood gap vs iterations{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"ll_gap_vs_iterations{noise_tag}.png",
        )

    print(f"Plots saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()