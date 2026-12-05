"""
Plot MCMC summary metrics.

Encoding:
  - Colour: number of chains (n_chains)
  - X-axis: number of forward solver calls (calls)
  - Y-axis: metric value
Creates three PNG files per noise level:
  1. SSIM vs iterations (with ±1 SD error bars)
  2. Source RMSE vs iterations (with ±1 SD error bars)
  3. Log-likelihood gap vs iterations


    python MCMC_MH/MCMC_plotter.py data/mcmc_test1_summary.csv --outdir visual/MCMC/{beta_min}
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
        # Select the subset of data for this number of chains and sort by calls
        subset = data[data["n_chains"] == chain].sort_values("calls")

        if subset.empty:
            continue

        x = subset["calls"].to_numpy()
        y = subset[metric].to_numpy()
        colour = chain_colours[chain]

        # Add error bars if the error column is provided and exists in the DataFrame
        if error_col and error_col in subset.columns:
            sd = subset[error_col].fillna(0).to_numpy()
            lo, hi = y - sd, y + sd
            
            if metric == "ssim":
                hi = np.minimum(hi, 1.0)      # SSIM cannot exceed 1

            ax.plot(x, y, color=colour, linestyle="-", marker="o",linewidth=1.8, markersize=5)
            ax.fill_between(x, lo, hi, color=colour, alpha=0.10, linewidth=0)
        else:
            ax.plot(x, y, color=colour, linestyle="-", marker="o",linewidth=1.8, markersize=5)

    ax.set_xscale("log")

    # ll_gap has large values which distorts the plot
    if metric == "ll_gap":
        ax.set_yscale("symlog", linthresh=100)
    
    ax.set_xlabel("Number of forward solver calls (calls)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="major", alpha=0.3)

    # Legend for number of chains.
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

    # For the SSIM plot disregard chain = 1
    if metric == "ssim":
        multi = data[data["n_chains"] != 1]["ssim"]
        lo = multi.min()
        pad = (1.0 - lo) * 0.3
        ax.set_ylim(lo - pad, 1.0 + 0.1 * pad)
        ax.text(0.02, 0.04, "1-chain curve continues below the axis",transform=ax.transAxes, fontsize=8, alpha=0.7)
   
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
        "ssim", "rmse", "ll_gap", "calls",
    }

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # The supplied summary already has one row per hyperparameter combination but agg combines duplicates if present.
    agg = {
        "ssim": "mean",
        "rmse": "mean",
        "ll_gap": "median",
        "calls": "mean",
        "success_rate": "mean"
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
            f"SSIM vs forward solver calls{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"ssim_vs_calls{noise_tag}.png",
            error_col="ssim_sd",
        )
        plot_metric(
            subset, "rmse", "Mean source RMSE",
            f"Source RMSE vs forward solver calls{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"rmse_vs_calls{noise_tag}.png",
            error_col="rmse_sd",
        )
        plot_metric(
            subset, "ll_gap", "Median log-likelihood gap",
            f"Log-likelihood gap vs forward solver calls{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"ll_gap_vs_calls{noise_tag}.png",
        )
        plot_metric(
            subset, "success_rate", "Success rate",
            f"Success rate vs forward solver calls{'' if noise is None else f' (noise = {noise:g})'}",
            out_dir / f"success_rate_vs_calls{noise_tag}.png",
        )

    print(f"Plots saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()