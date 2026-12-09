"""
Plot MCMC summary metrics.

Encoding:
  - Colour: number of chains (n_chains)
  - X-axis: number of forward solver calls (calls)
  - Y-axis: metric value
Creates four PNG files per noise level:
  1. SSIM vs calls (with ±1 SD error bars)
  2. Source RMSE vs calls (with ±1 SD error bars)
  3. Log-likelihood gap vs calls 
  4. Success rate vs calls


    python MCMC_MH/MCMC_plotter.py MCMC_MH/data/mcmc_test1_summary.csv --outdir visual/MCMC
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_metric_by_beta(
    data, metric, ylabel, title, output_path, lo_col=None, hi_col=None
):
    'Plot one metric across all beta_min values.'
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
    fig, axes = plt.subplots(1, len(betas), figsize=(15, 4.8), sharex=True, sharey=True, squeeze=False)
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

            # Add the interval bands
            if lo_col and hi_col and {lo_col, hi_col} <= set(subset.columns):
                ax.fill_between(
                    x,
                    subset[lo_col].to_numpy(),
                    subset[hi_col].to_numpy(),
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
            ax.axhline(-10, color="grey", linestyle="--", linewidth=1) # success threshold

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

            for ax in axes:
                ax.text(0.98, 0.03, "1-chain curve partly outside plot",
                        transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=8, color="grey")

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
        "n_chains", "n_iter", "beta_min", "calls",
        "ssim", "ssim_q25", "ssim_q75",
        "rmse", "rmse_q25", "rmse_q75",
        "ll_gap", "ll_gap_q25", "ll_gap_q75",
        "success_rate", "success_ci_low", "success_ci_high",
    }

    missing = required.difference(df.columns)

    if missing:
        raise ValueError(
            f"CSV is missing required columns: {sorted(missing)}"
        )

    # Aggregate data
    group_cols = (["noise"] if "noise" in df.columns else []) + ["n_chains", "beta_min", "n_iter"]
    if df.duplicated(group_cols).any():
        raise ValueError(f"Summary CSV has duplicate rows for {group_cols}.")


    # Generate separate figures for each noise level
    noise_levels = (
        sorted(df["noise"].unique())
        if "noise" in df.columns
        else [None]
    )

    for noise in noise_levels:

        subset = df if noise is None else df[df["noise"] == noise]
        noise_tag = "" if noise is None else f"_noise_{noise:g}"
        noise_title = "" if noise is None else f" (noise = {noise:g})"

        # SSIM plot
        plot_metric_by_beta(
            subset,
            "ssim",
            "SSIM (median, IQR over runs)",
            f"SSIM vs forward solver calls{noise_title}",
            out_dir / f"ssim_vs_calls{noise_tag}.png",
            lo_col="ssim_q25", hi_col="ssim_q75"
        )

        # RMSE plot
        plot_metric_by_beta(
            subset,
            "rmse",
            "Source RMSE (median, IQR over runs)",
            f"Source RMSE vs forward solver calls{noise_title}",
            out_dir / f"rmse_vs_calls{noise_tag}.png",
            lo_col="rmse_q25", hi_col="rmse_q75"
        )

        # logL gap plot
        plot_metric_by_beta(
            subset,
            "ll_gap",
            "Log-likelihood gap (median, IQR over runs)",
            f"Log-likelihood gap vs forward solver calls{noise_title}",
            out_dir / f"ll_gap_vs_calls{noise_tag}.png",
            lo_col="ll_gap_q25", hi_col="ll_gap_q75"
        )

        # Success rate plot
        plot_metric_by_beta(
            subset,
            "success_rate",
            "Success rate (95% Wilson CI)",
            f"Success rate vs forward solver calls{noise_title}",
            out_dir / f"success_rate_vs_calls{noise_tag}.png",
            lo_col="success_ci_low", hi_col="success_ci_high"
        )

    print(f"Plots saved to: {out_dir.resolve()}")

if __name__ == "__main__":
    main()