"""Turns results/results.csv into the scaling charts and prints a summary table."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = [BLUE, ORANGE, AQUA]
BYTES_PER_FLOAT = 4


def set_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 150,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "legend.frameon": False,
    })


def load(path):
    df = pd.read_csv(path)
    failed = df[df.status != "PASS"]
    if not failed.empty:
        print(f"WARNING: {len(failed)} run(s) did not PASS the correctness check:")
        print(failed.to_string(index=False))
    # Re-running a job appends new rows; keep only the latest run of each configuration.
    return df.drop_duplicates(subset=["version", "L", "d", "workers"], keep="last")


def power_of_two_axis(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.minorticks_off()


def plot_omp_scaling(df, out_dir, L=2048):
    cpu = df[(df.version == "cpu_omp") & (df.L == L)].sort_values("workers")
    if cpu.empty or 1 not in cpu.workers.values:
        print(f"omp_scaling.png skipped: need cpu_omp runs at L={L} including 1 thread")
        return
    threads = cpu.workers.to_numpy()
    times = cpu.time_ms.to_numpy()
    speedup = times[threads == 1][0] / times

    fig, (ax_time, ax_speed) = plt.subplots(1, 2, figsize=(10, 4))
    ax_time.plot(threads, times, "o-", color=BLUE)
    ax_time.set(title=f"cpu_omp time, L={L}", xlabel="OpenMP threads", ylabel="time (ms)")
    power_of_two_axis(ax_time, threads)

    ax_speed.plot(threads, threads, "--", color=MUTED, linewidth=1.5, label="ideal")
    ax_speed.plot(threads, speedup, "o-", color=BLUE, label="measured")
    ax_speed.set(title="Speedup over 1 thread", xlabel="OpenMP threads", ylabel="speedup")
    power_of_two_axis(ax_speed, threads)
    ax_speed.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "omp_scaling.png")
    plt.close(fig)


def plot_cpu_vs_gpu(df, out_dir, cpu_threads=16):
    series = [
        (f"cpu_omp ({cpu_threads} threads)", df[(df.version == "cpu_omp") & (df.workers == cpu_threads)]),
        ("gpu_naive", df[df.version == "gpu_naive"]),
        ("gpu_tiled", df[df.version == "gpu_tiled"]),
    ]
    series = [(name, rows.sort_values("L"), color)
              for (name, rows), color in zip(series, SERIES) if not rows.empty]
    if not series:
        print("cpu_vs_gpu.png skipped: no cpu_omp or gpu runs found")
        return
    all_L = sorted(set().union(*(set(rows.L) for _, rows, _ in series)))

    fig, (ax_time, ax_rate) = plt.subplots(1, 2, figsize=(10, 4))
    for name, rows, color in series:
        ax_time.plot(rows.L, rows.time_ms, "o-", color=color, label=name)
        ax_rate.plot(rows.L, rows.gflops, "o-", color=color, label=name)
    ax_time.set(title="Attention time vs sequence length", xlabel="L (tokens)", ylabel="time (ms, log)")
    ax_time.set_yscale("log")
    ax_rate.set(title="Achieved throughput", xlabel="L (tokens)", ylabel="GFLOP/s (log)")
    ax_rate.set_yscale("log")
    for ax in (ax_time, ax_rate):
        power_of_two_axis(ax, all_L)
    ax_time.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "cpu_vs_gpu.png")
    plt.close(fig)


def comm_bytes(L, d, P):
    return 2 * L * d * BYTES_PER_FLOAT * (P - 1) / P


def fit_comm_model(p2_rows):
    """Fits comm_ms = alpha + bytes * inv_bw to the P = 2 runs. Returns (alpha_ms, inv_bw_ms_per_byte)."""
    x = np.array([comm_bytes(r.L, r.d, 2) for r in p2_rows.itertuples()])
    y = p2_rows.comm_ms.to_numpy()
    if len(x) >= 2 and np.ptp(x) > 0:
        inv_bw, alpha = np.polyfit(x, y, 1)
        if alpha >= 0 and inv_bw > 0:
            return alpha, inv_bw
    # One point, or a fit with a negative intercept: assume alpha = 0.
    return 0.0, float(x @ y / (x @ x))


def predict_time(L, d, P, compute_1gpu, alpha, inv_bw):
    comm = 0.0 if P == 1 else alpha + comm_bytes(L, d, P) * inv_bw
    return compute_1gpu / P + comm


def gpu_label(p):
    return {1: "1 GPU", 2: "2 GPUs\n1 node", 4: "4 GPUs\n2 nodes"}.get(p, f"{p} GPUs")


def plot_mpi_scaling(df, out_dir):
    mpi = df[df.version == "mpi_gpu"].sort_values(["L", "workers"])
    groups = [(L, rows) for L, rows in mpi.groupby("L") if 1 in rows.workers.values]
    if not groups:
        print("mpi_scaling.png skipped: need mpi_gpu runs including P=1")
        return

    # One panel per L: a stacked bar per GPU count, computation (blue) under communication (orange).
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.2), squeeze=False)
    for ax, (L, rows) in zip(axes[0], groups):
        t1 = rows[rows.workers == 1].time_ms.iloc[0]
        x = np.arange(len(rows))
        ax.bar(x, rows.compute_ms, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2,
               label="computation")
        ax.bar(x, rows.comm_ms, width=0.6, bottom=rows.compute_ms, color=ORANGE, edgecolor=SURFACE,
               linewidth=2, label="communication")
        for xi, r in zip(x, rows.itertuples()):
            gain = "baseline" if r.workers == 1 else f"{t1 / r.time_ms:.2f}x faster"
            ax.text(xi, r.time_ms, f"{r.time_ms:.2f} ms\n{gain}", ha="center", va="bottom",
                    fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([gpu_label(p) for p in rows.workers])
        ax.set(title=f"L = {L} words", ylabel="time per attention (ms)")
        ax.set_ylim(0, rows.time_ms.max() * 1.3)
        ax.grid(axis="x", visible=False)
    axes[0][0].legend(loc="upper right")
    fig.suptitle("Multi-GPU attention: more GPUs shrink computation, but communication grows",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "mpi_scaling.png")
    plt.close(fig)


def plot_mpi_model(df, out_dir):
    mpi = df[df.version == "mpi_gpu"].sort_values(["L", "workers"])
    p2 = mpi[mpi.workers == 2]
    if p2.empty:
        print("mpi_model.png skipped: need mpi_gpu runs at P=2 to calibrate the model")
        return
    alpha, inv_bw = fit_comm_model(p2)
    print(f"\nComm model from P=2: alpha = {alpha:.3f} ms, BW = {1.0 / (inv_bw * 1e6):.2f} GB/s")

    # Compare predicted and measured time for every run the model was not calibrated on (P > 2).
    labels, measured, predicted = [], [], []
    for L, rows in mpi.groupby("L"):
        base = rows[rows.workers == 1]
        if base.empty:
            continue
        compute1, d = base.compute_ms.iloc[0], int(base.d.iloc[0])
        for r in rows[rows.workers > 2].itertuples():
            pred = predict_time(L, d, r.workers, compute1, alpha, inv_bw)
            err = 100.0 * (pred - r.time_ms) / r.time_ms
            print(f"L={L} P={r.workers}: predicted {pred:.3f} ms, measured {r.time_ms:.3f} ms, "
                  f"error {err:+.1f}%")
            labels.append(f"L = {L}\n{r.workers} GPUs, 2 nodes")
            measured.append(r.time_ms)
            predicted.append(pred)
    if not labels:
        return

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - 0.18, predicted, width=0.36, color=MUTED, edgecolor=SURFACE, label="predicted by model")
    ax.bar(x + 0.18, measured, width=0.36, color=ORANGE, edgecolor=SURFACE, label="measured")
    top = max(max(predicted), max(measured)) * 1.45
    for xi, pred, meas in zip(x, predicted, measured):
        ax.text(xi - 0.18, pred, f"{pred:.2f} ms", ha="center", va="bottom", fontsize=9)
        ax.text(xi + 0.18, meas, f"{meas:.2f} ms", ha="center", va="bottom", fontsize=9)
        ax.text(xi, max(pred, meas) + 0.12 * top, f"model {100.0 * (meas - pred) / meas:.0f}% too low",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set(title="Model calibrated inside one node misses the slower network",
           ylabel="time per attention (ms)")
    ax.set_ylim(0, top)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "mpi_model.png")
    plt.close(fig)


def print_summary(df):
    cols = ["version", "L", "d", "workers", "time_ms", "comm_ms", "compute_ms", "h2d_ms",
            "gflops", "max_abs_err", "status"]
    table = df[cols].sort_values(["version", "L", "workers"])
    print("\nSummary (latest run of each configuration)")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}",
                          formatters={"max_abs_err": lambda v: f"{v:.2e}"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/results.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    df = load(args.csv)
    print_summary(df)
    plot_omp_scaling(df, out_dir)
    plot_cpu_vs_gpu(df, out_dir)
    plot_mpi_scaling(df, out_dir)
    plot_mpi_model(df, out_dir)
    print(f"\nCharts written to {out_dir}/")


if __name__ == "__main__":
    main()
