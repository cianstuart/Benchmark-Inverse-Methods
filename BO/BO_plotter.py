"""
Plot BO benchmark metrics. (not summary as it is not complete yet)

Encoding:
    One line per config (pca/scalar * batch_size)
        Colour: pca/scalar
        Linestyle: batch_size
    Left subplot compares metric to forward solver calls
    Right subplot compares metric to solver time in minutes

        python BO/BO_plotter.py BO/data/bo_test1_results.csv --outdir visual/BO
    """
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullFormatter

SUCCESS_CRITERIA_GAP = -10.0
CONFIGS = ["surrogate", "batch_size"]
PROBLEMS = ["noise", "config", "seed"]  # defines problem instance

SURROGATE_COLOURS = {"scalar": "tab:blue", "pca": "tab:orange"}
MARKERS = ["o", "^"]
LINESTYLES = ["-", "--"]

# Make BO summary here as the run isnt complete yet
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

def complete_groups(df):
    # Keep only complete groups, all problems which have been solved for each combination
    n_configs = df.groupby(CONFIGS).ngroups
    n_checkpoints = df["n_iter"].nunique()
    counts = df.groupby(PROBLEMS).size()
    keep = counts[counts == n_configs * n_checkpoints].index
    return df.set_index(PROBLEMS).loc[keep].reset_index(), len(keep)

def summarise(df):
    "Median and IQR per configuration and checkpoint, plus success rate with Wilson CI."
    df = df.assign(success=df["loglik_gap"] > SUCCESS_CRITERIA_GAP,
                   time_min=df["solver_time"] / 60)

    summary = df.groupby(["noise"] + CONFIGS + ["n_iter"]).agg(
        calls=("solver_calls", "median"),
        time=("time_min", "median"),
        ssim=("ssim", "median"), ssim_q25=("ssim", q25), ssim_q75=("ssim", q75),
        rmse=("rmse_sources", "median"), rmse_q25=("rmse_sources", q25), rmse_q75=("rmse_sources", q75),
        ll_gap=("loglik_gap", "median"), ll_gap_q25=("loglik_gap", q25), ll_gap_q75=("loglik_gap", q75),
        n_runs=("success", "size"),
        n_success=("success", "sum"),
    ).reset_index()

    summary["success_rate"] = summary["n_success"] / summary["n_runs"]
    summary["success_ci_low"], summary["success_ci_high"] = wilson_ci(summary["n_success"], summary["n_runs"])
    return summary

def plot_metric(data, metric, ylabel, title, output_path, lo_col=None, hi_col=None):
    "Two subplots (calls and time), one line per config"
    q_values = sorted(data["batch_size"].unique())
    markers = {q: MARKERS[i % len(MARKERS)] for i, q in enumerate(q_values)} # assigns marker to each batch size
    styles = {q: LINESTYLES[i % len(LINESTYLES)] for i, q in enumerate(q_values)} # assigns linestyle to each batch size

    fig, axes = plt.subplots(1,2, figsize=(13, 4.8), sharey=True)
    x_axes =[("calls", "Forward solver calls"), ("time", "Solver time (minutes)")]

    for ax, (x_col, x_label) in zip(axes, x_axes):
        for (surrogate, q), subset in data.groupby(CONFIGS):
            subset = subset.sort_values("n_iter")
            x = subset[x_col].to_numpy()
            colour = SURROGATE_COLOURS.get(surrogate, "gray")

            # Add interval band
            if lo_col and hi_col:
                ax.fill_between(x, subset[lo_col].to_numpy(), subset[hi_col].to_numpy(), color=colour, alpha=0.15, linewidth=0)

            ax.plot(x, subset[metric].to_numpy(), color=colour, linestyle=styles[q], marker=markers[q], linewidth=1.8, markersize=5)

        ax.set_xscale("log")
        # add custom ticks for calls and time
        if x_col == "calls":
            ticks = [50, 100, 200, 400, 700]
        else:
            ticks = [2, 5, 10, 30, 60, 120, 240]          # minutes
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())     

        # alternative scale for ll gap
        if metric == "ll_gap":
            ax.set_yscale("symlog", linthresh=100)
            ax.axhline(SUCCESS_CRITERIA_GAP, color="gray", linestyle="--", linewidth=1)

        ax.set_xlabel(x_label, fontsize=10)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, which="major", alpha=0.3)

    axes[0].set_ylabel(ylabel, fontsize=10)
    axes[0].set_title("VS Forward solver calls", fontsize=12, pad=7)
    axes[1].set_title("VS Solver time", fontsize=12, pad=7)

    # Legend
    handles = [Line2D([0], [0], color=SURROGATE_COLOURS.get(s, "gray"), linestyle=styles[q],
                      lw=2, marker=markers[q], label=f"{s.upper() if s=='pca' else s.capitalize()} q={q}") for (s,q) in data.groupby(CONFIGS).groups]

    fig.suptitle(title, fontsize=13, y=0.98)
    fig.legend(handles=handles, title="Configuration", loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=len(handles), fontsize=9,
               title_fontsize=9, frameon=False, handlelength=4.0)
    fig.tight_layout(rect=[0, 0, 1, 0.84], pad=0.8, w_pad=1.2)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Plot BO summary metrics")
    parser.add_argument("csv", nargs="?", default="BO/data/bo_test1_results.csv", help="CSV file with BO results")
    parser.add_argument("--outdir", default=Path("visual/BO"), help="Output directory for plots")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"No data found in CSV file.")

    df, n_problems = complete_groups(df)
    if n_problems == 0:
        raise ValueError("No complete groups found in the data.")

    summary = summarise(df)

    # plot summary metrics
    noise = summary["noise"].iloc[0] # one noise level
    n_runs = int(summary["n_runs"].iloc[0])
    title_suffix = f" (Noise={noise}, {n_runs} runs per config)"

    # ssim, rmse, ll_gap, success_rate
    plots = [
        ("ssim", "SSIM (median, IQR over runs)", "SSIM", "bo_ssim", "ssim_q25", "ssim_q75"),
        ("rmse", "Source RMSE (median, IQR over runs)", "Source RMSE", "bo_rmse", "rmse_q25", "rmse_q75"),
        ("ll_gap", "Log-likelihood gap (median, IQR over runs)", "Log-likelihood Gap", "bo_ll_gap",
         "ll_gap_q25", "ll_gap_q75"),
        ("success_rate", "Success rate (95% Wilson CI)", "Success Rate", "bo_success_rate",
         "success_ci_low", "success_ci_high") 
    ]

    for metric, ylabel, title, filename, lo, hi in plots:
        plot_metric(summary, metric, ylabel, title + title_suffix, outdir / f"{filename}_noise_{noise:g}.png", lo_col=lo, hi_col=hi)

    print(f"{n_problems} complete config/seed groups used")
    print(f"Plots saved to {outdir.resolve()}")

if __name__ == "__main__":
    main()
