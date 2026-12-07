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


    python MCMC_MH/MCMC_plotter.py MCMC_MH/data/mcmc_test1_summary.csv --outdir visual/MCMC
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_metric_by_beta(
    data, metric, ylabel, title, output_path, error_col=None
):
    "Plot one metric across all beta_min values."
    # Sort the beta_min and n_chains values.
    betas = sorted(data["beta_min"].unique())
    chains = sorted(data["n_chains"].unique())

    # Assign a consistent colour map for each number of chains.
    cmap = plt.get_cmap("tab10")
    chain_colours = {
        chain: cmap(i % 10)
        for i, chain in enumerate(chains)
    }

    # Create one subplot per beta_min value.
    fig, axes = plt.subplots(
        1, len(betas),
        figsize=(15, 4.8),
        sharex=True,
        sharey=True,
        squeeze=False
    )
    axes = axes.ravel()

    for ax, beta in zip(axes, betas):
        # Filter the data for the current beta_min value.
        beta_data = data[
            np.isclose(data["beta_min"], beta)
        ]

        for chain in chains:
            # Filter the data for the current number of chains and sort by calls.
            subset = beta_data[
                beta_data["n_chains"] == chain
            ].sort_values("calls")

            if subset.empty:
                continue

            # Determine x and y 
            x = subset["calls"].to_numpy()
            y = subset[metric].to_numpy()
            colour = chain_colours[chain]

            # Add standard deviation bands if available
            if error_col and error_col in subset.columns:

                sd = subset[error_col].fillna(0).to_numpy()

                lo = y - sd
                hi = y + sd

                if metric == "ssim":
                    hi = np.minimum(hi, 1.0)

                ax.fill_between(
                    x, lo, hi,
                    color=colour,
                    alpha=0.12,
                    linewidth=0
                )

            ax.plot(
                x, y,
                color=colour,
                linestyle="-",
                marker="o",
                linewidth=1.8,
                markersize=5
            )

        ax.set_xscale("log")

        # Log-likelihood gap has a large range of values.
        if metric == "ll_gap":
            ax.set_yscale("symlog", linthresh=100)

        ax.set_title(
            rf"$\beta_{{\min}} = {beta:g}$",
            fontsize=12,
            pad=7
        )

        ax.set_xlabel(
            "Forward solver calls",
            fontsize=10
        )

        ax.tick_params(axis="both", labelsize=9)

        ax.grid(
            True,
            which="major",
            alpha=0.3
        )

    axes[0].set_ylabel(ylabel, fontsize=10)

    # For SSIM, disregard the 1-chain curve when setting the y-axis limits
    if metric == "ssim":

        multi = data[data["n_chains"] != 1]["ssim"]

        if not multi.empty:

            lo = multi.min()
            pad = (1.0 - lo) * 0.3

            axes[0].set_ylim(
                lo - pad,
                1.0 + 0.1 * pad
            )


    # Create one legend
    handles = [
        Line2D(
            [0], [0],
            color=chain_colours[c],
            lw=2,
            marker="o",
            label=f"{c} chain(s)"
        )
        for c in chains
    ]

    # Main title
    fig.suptitle(
        title,
        fontsize=13,
        y=0.98
    )

    # Shared legend below title
    fig.legend(
        handles=handles,
        title="Number of chains",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=len(chains),
        fontsize=9,
        title_fontsize=9,
        frameon=False
    )

    # Reduce white space around the subplots and legend.
    fig.tight_layout(
        rect=[0, 0, 1, 0.84],
        pad=0.8,
        w_pad=1.2
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "csv",
        nargs="?",
        default="data/mcmc_test1_summary.csv",
        help="Path to the summary CSV"
    )

    parser.add_argument(
        "--outdir",
        default="figures",
        help="Directory for generated plots"
    )

    args = parser.parse_args()

    # Data paths
    csv_path = Path(args.csv)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load CSV and check for required columns
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("The CSV file contains no data.")

    required = {
        "n_chains",
        "n_iter",
        "beta_min",
        "ssim",
        "rmse",
        "ll_gap",
        "success_rate",
        "calls"
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}"
        )

    # Aggregate metrics and statistics 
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

    # Group by noise, number of chains, beta_min, and number of iterations.
    group_cols = [
        "n_chains",
        "beta_min",
        "n_iter"
    ]

    if "noise" in df.columns:
        group_cols.insert(0, "noise")

    df = df.groupby(
        group_cols,
        as_index=False
    ).agg(agg)

    # Generate separate figures for each noise level
    noise_levels = (
        sorted(df["noise"].unique())
        if "noise" in df.columns
        else [None]
    )

    for noise in noise_levels:

        subset = (
            df if noise is None
            else df[df["noise"] == noise]
        )

        noise_tag = (
            "" if noise is None
            else f"_noise_{noise:g}"
        )

        noise_title = (
            "" if noise is None
            else f" (noise = {noise:g})"
        )

        # SSIM plot
        plot_metric_by_beta(
            subset,
            "ssim",
            "Mean SSIM",
            f"SSIM vs forward solver calls{noise_title}",
            out_dir / f"ssim_vs_calls{noise_tag}.png",
            error_col="ssim_sd"
        )

        # RMSE plot
        plot_metric_by_beta(
            subset,
            "rmse",
            "Mean source RMSE",
            f"Source RMSE vs forward solver calls{noise_title}",
            out_dir / f"rmse_vs_calls{noise_tag}.png",
            error_col="rmse_sd"
        )

        # logL gap plot
        plot_metric_by_beta(
            subset,
            "ll_gap",
            "Median log-likelihood gap",
            f"Log-likelihood gap vs forward solver calls{noise_title}",
            out_dir / f"ll_gap_vs_calls{noise_tag}.png"
        )

        # Success rate plot
        plot_metric_by_beta(
            subset,
            "success_rate",
            "Success rate",
            f"Success rate vs forward solver calls{noise_title}",
            out_dir / f"success_rate_vs_calls{noise_tag}.png"
        )

    print(f"Plots saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()