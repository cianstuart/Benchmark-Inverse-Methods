"""
Plot PSO summary metrics.

Encoding:
  - Colour: number of particles (n_particles)
  - X-axis: number of forward solver calls (calls)
  - Y-axis: metric value
Creates four PNG files per noise level:
  1. SSIM vs calls (with IQR error bars)
  2. Source RMSE vs calls (with UQR error bars)
  3. Log-likelihood gap vs calls (with IQR error bars)
  4. Success rate vs calls (with 95% Wilson CI error bars)

    python PSO/PSO_plotter.py PSO/data/pso_test1_summary.csv --outdir visual/PSO
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def plot_metric_by_option(data, metric, ylabel, title, output_path, lo_col=None, hi_col=None):
    'Plot one metric across all options'
    # Sort the option and n_particles values.
    options = sorted(data["option"].unique())
    particles = sorted(data["n_particles"].unique())

    # Assign a consistent colour map for each number of particles.
    cmap = plt.get_cmap("tab10")
    particle_colours = {
        particle: cmap(i % 10)
        for i, particle in enumerate(particles)
    }

    # Create one subplot per option.
    fig, axes = plt.subplots(1, len(options), figsize=(15, 4.8), sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()

    for ax, option in zip(axes, options):
        # Filter the data for the current option value.
        option_data = data[
            np.isclose(data["option"], option)
        ]

        for particle in particles:
            # Filter the data for the current number of particles and sort by calls.
            subset = option_data[
                option_data["n_particles"] == particle
            ].sort_values("calls")

            if subset.empty:
                continue

            # Determine x and y 
            x = subset["calls"].to_numpy()
            y = subset[metric].to_numpy()
            colour = particle_colours[particle]

            # Add interval bands
            if lo_col and hi_col and {lo_col, hi_col} <= set(subset.columns):
                ax.fill_between(
                    x,
                    subset[lo_col].to_numpy(),
                    subset[hi_col].to_numpy(),
                    color=colour,
                    alpha=0.2,
                    linewidth=0
                )


            ax.plot(x, y, color=colour, linestyle="-", marker="o", linewidth=1.8, markersize=5)

        ax.set_xscale("log")

        # Alternative scale for ll gap
        if metric == "ll_gap":
            ax.set_yscale("symlog", linthresh=100)
            ax.axhline(-10, color="grey", linestyle="--", linewidth=1) # success threshold

        ax.set_title(rf"Option = {option:g}", fontsize=12, pad=7)
        ax.set_xlabel("Forward solver calls", fontsize=10)
        ax.tick_params(axis="both", labelsize=9)
        ax.grid(True, which="major", alpha=0.3)

    axes[0].set_ylabel(ylabel, fontsize=10)

    # Create a legend for the number of particles.
    handles = [Line2D([0], [0], color=particle_colours[p], lw=2, marker="o", label=f"{p} particle(s)") for p in particles]

    # Main title
    fig.suptitle(title, fontsize=13, y=0.98)

    # Shared legend below title
    fig.legend(handles=handles, title="Number of particles", loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=len(particles), fontsize=9, title_fontsize=9, frameon=False)

    # Reduce white space around the subplots and legend.
    fig.tight_layout(rect=[0, 0, 1, 0.84], pad=0.8, w_pad=1.2)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Plot PSO summary metrics.")
    parser.add_argument("csv", nargs="?", default="data/pso_test1_summary.csv", help="Path to the PSO summary CSV file.")
    parser.add_argument("--outdir", default=Path("visual/PSO"), help="Output directory for the plots.")
    args = parser.parse_args()

    # paths
    csv_path = Path(args.csv)
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the summary CSV file.
    df = pd.read_csv(csv_path)

    if df.empty:
        raise ValueError("The CSV file contains no data.")

    # Aggregate data
    group_cols = (["noise"] if "noise" in df.columns else []) + ["n_particles", "option", "n_iterations"]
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
        noise_tag - "" if noise is None else f"_noise_{noise:g}"
        noise_title = "" if noise is None else f" (Noise = {noise:g})"

        # SSIM plot
        plot_metric_by_option(
            data=subset,
            metric="ssim",
            ylabel="SSIM (median, IQR over runs)",
            title=f"SSIM vs Forward Solver Calls{noise_title}",
            output_path=output_dir / f"ssim_vs_calls{noise_tag}.png",
            lo_col="ssim_lo",
            hi_col="ssim_hi"
        )

        # RMSE plot
        plot_metric_by_option(
            data=subset,
            metric="rmse",
            ylabel="Source RMSE (median, IQR over runs)",
            title=f"Source RMSE vs Forward Solver Calls{noise_title}",
            output_path=output_dir / f"rmse_vs_calls{noise_tag}.png",
            lo_col="rmse_lo",
            hi_col="rmse_hi"
        )

        # Log-likelihood gap plot
        plot_metric_by_option(
            data=subset,
            metric="ll_gap",
            ylabel="Log-likelihood gap (median, IQR over runs)",
            title=f"Log-likelihood Gap vs Forward Solver Calls{noise_title}",
            output_path=output_dir / f"ll_gap_vs_calls{noise_tag}.png",
            lo_col="ll_gap_lo",
            hi_col="ll_gap_hi"
        )

        # Success rate plot
        plot_metric_by_option(
            data=subset,
            metric="success_rate",
            ylabel="Success Rate (median, 95% CI over runs)",
            title=f"Success Rate vs Forward Solver Calls{noise_title}",
            output_path=output_dir / f"success_rate_vs_calls{noise_tag}.png",
            lo_col="success_ci_low",
            hi_col="success_ci_high"
        )

    print(f"Plots saved to {output_dir.resolve()}")

if __name__ == "__main__":
    main()