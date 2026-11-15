# analysis/plot.py

**What this file is for:** turning `results/results.csv` into the three performance charts of the
presentation, fitting and testing the performance model, and printing a summary table.

**Run:** `python3 analysis/plot.py` (options `--csv` and `--out` change the input file and output folder).
**Needs:** Python 3 with numpy, pandas and matplotlib.

| Output | What it shows |
| --- | --- |
| `results/omp_scaling.png` | CPU time and speedup vs OpenMP threads at L = 2048 |
| `results/cpu_vs_gpu.png` | time and GFLOP/s vs L for cpu_omp (16 threads), gpu_naive, gpu_tiled |
| `results/mpi_scaling.png` | measured, ideal and predicted multi-GPU speedup, and where the time goes |

## The performance model in plain words

With P GPUs, each GPU does 1 / P of the compute, but first every rank must receive the parts of K and V
that it does not have:

* `T_pred(P) = T_compute(1 GPU) / P + T_comm(P)`
* `T_comm(P) = alpha + bytes(P) / BW`, where `bytes(P) = 2 L d 4 (P - 1) / P`

`alpha` is a fixed start-up cost per communication (latency) and `BW` the bandwidth. The script measures
`comm_ms` at P = 2 for two values of L, which gives two points (bytes, time) on a straight line; the
intercept of that line is `alpha` and the slope is `1 / BW`. It then predicts the time at P = 4 and prints
how far off the prediction is.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 2)

```python
"""Turns results/results.csv into the scaling charts and prints a summary table."""

```

The module docstring, a one-line description shown by `--help`. Line 2 is blank.

### Chunk 2 (lines 3 to 5)

```python
import argparse
from pathlib import Path

```

`argparse` reads the command line options, `Path` handles file paths.

### Chunk 3 (lines 6 to 11)

```python
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```

`matplotlib.use("Agg")` selects a backend that draws straight into image files without opening a window.
This is required on a cluster node (there is no screen) and must come before `pyplot` is imported. Then
pyplot (plotting), numpy (arrays and the fit) and pandas (reading and filtering the CSV).

### Chunk 4 (lines 12 to 17)

```python

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = [BLUE, ORANGE, AQUA]
BYTES_PER_FLOAT = 4

```

Colours used by every chart: a blue, orange and aqua that are easy to tell apart (also for colour blind
readers), dark text, grey axes and grid lines, and an off-white background. `SERIES` is the fixed order in
which lines get colours. `BYTES_PER_FLOAT = 4` because FP32 numbers are 4 bytes. Lines 12 and 17 are blank.

### Chunk 5 (lines 18 to 23)

```python

def set_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
```

After a blank line, `set_style` changes matplotlib's defaults once for all charts. These lines give the
figure, the plot area and saved files the same background colour.

### Chunk 6 (lines 24 to 29)

```python
        "figure.dpi": 150,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.titleweight": "bold",
```

150 dots per inch for sharp slides, 10 point text, dark text and labels, grey axis lines, bold titles.

### Chunk 7 (lines 30 to 35)

```python
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
```

Remove the top and right border lines (they carry no information), turn on a light grid, and draw it
**behind** the data (`axisbelow`), so grid lines do not cut through the bars.

### Chunk 8 (lines 36 to 43)

```python
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "legend.frameon": False,
    })


```

Grey tick labels, 2-point lines, 7-point markers, and legends without a box around them. Line 41 closes the
dictionary and the call. Lines 42 and 43 are blank.

### Chunk 9 (lines 44 to 46)

```python
def load(path):
    df = pd.read_csv(path)
    failed = df[df.status != "PASS"]
```

`load` reads the CSV into a pandas DataFrame (a table) and selects the rows whose status is not PASS.

### Chunk 10 (lines 47 to 49)

```python
    if not failed.empty:
        print(f"WARNING: {len(failed)} run(s) did not PASS the correctness check:")
        print(failed.to_string(index=False))
```

If there are any, they are printed as a warning, so a wrong result can never slip silently into a chart.

### Chunk 11 (lines 50 to 53)

```python
    # Re-running a job appends new rows; keep only the latest run of each configuration.
    return df.drop_duplicates(subset=["version", "L", "d", "workers"], keep="last")


```

Every job run appends new lines. `drop_duplicates` keeps only the last line for each combination of
version, L, d and workers, so after rerunning a job the newest numbers are used. Lines 52 and 53 are blank.

### Chunk 12 (lines 54 to 59)

```python
def power_of_two_axis(ax, values):
    ax.set_xscale("log", base=2)
    ax.set_xticks(values)
    ax.set_xticklabels([str(v) for v in values])
    ax.minorticks_off()

```

`power_of_two_axis` puts an axis on a log scale with base 2 (so 1, 2, 4, 8, 16 are evenly spaced), puts a
tick exactly at each measured value, labels the ticks with plain numbers, and turns off the small extra
ticks. Line 59 is blank.

### Chunk 13 (lines 60 to 65)

```python

def plot_omp_scaling(df, out_dir, L=2048):
    cpu = df[(df.version == "cpu_omp") & (df.L == L)].sort_values("workers")
    if cpu.empty or 1 not in cpu.workers.values:
        print(f"omp_scaling.png skipped: need cpu_omp runs at L={L} including 1 thread")
        return
```

After a blank line, **chart 1, `omp_scaling.png`.** Select the cpu_omp rows at L = 2048, sorted by thread count. A speedup needs
the 1-thread time, so if it is missing the chart is skipped with a message.

### Chunk 14 (lines 66 to 69)

```python
    threads = cpu.workers.to_numpy()
    times = cpu.time_ms.to_numpy()
    speedup = times[threads == 1][0] / times

```

`threads` and `times` become numpy arrays. Speedup is the 1-thread time divided by the time at each thread
count (`times[threads == 1][0]` picks the time where threads equals 1). Line 69 is blank.

### Chunk 15 (lines 70 to 74)

```python
    fig, (ax_time, ax_speed) = plt.subplots(1, 2, figsize=(10, 4))
    ax_time.plot(threads, times, "o-", color=BLUE)
    ax_time.set(title=f"cpu_omp time, L={L}", xlabel="OpenMP threads", ylabel="time (ms)")
    power_of_two_axis(ax_time, threads)

```

A figure with two side by side panels. The left panel plots time against threads, with the title and axis
labels, on the power of two axis.

### Chunk 16 (lines 75 to 80)

```python
    ax_speed.plot(threads, threads, "--", color=MUTED, linewidth=1.5, label="ideal")
    ax_speed.plot(threads, speedup, "o-", color=BLUE, label="measured")
    ax_speed.set(title="Speedup over 1 thread", xlabel="OpenMP threads", ylabel="speedup")
    power_of_two_axis(ax_speed, threads)
    ax_speed.legend()

```

The right panel: the ideal line (speedup equal to the number of threads, dashed grey) and the measured
speedup (blue), with a legend.

### Chunk 17 (lines 81 to 85)

```python
    fig.tight_layout()
    fig.savefig(out_dir / "omp_scaling.png")
    plt.close(fig)


```

`tight_layout` arranges the panels so labels do not overlap, the figure is saved as a PNG, and closed to
free memory. Lines 84 and 85 are blank.

### Chunk 18 (lines 86 to 91)

```python
def plot_cpu_vs_gpu(df, out_dir, cpu_threads=16):
    series = [
        (f"cpu_omp ({cpu_threads} threads)", df[(df.version == "cpu_omp") & (df.workers == cpu_threads)]),
        ("gpu_naive", df[df.version == "gpu_naive"]),
        ("gpu_tiled", df[df.version == "gpu_tiled"]),
    ]
```

**Chart 2, `cpu_vs_gpu.png`.** A list of (label, rows) pairs: cpu_omp with 16 threads, gpu_naive and gpu_tiled.

### Chunk 19 (lines 92 to 96)

```python
    series = [(name, rows.sort_values("L"), color)
              for (name, rows), color in zip(series, SERIES) if not rows.empty]
    if not series:
        print("cpu_vs_gpu.png skipped: no cpu_omp or gpu runs found")
        return
```

Each series gets its fixed colour and is sorted by L. Series with no data are dropped; if nothing is left,
the chart is skipped.

### Chunk 20 (lines 97 to 98)

```python
    all_L = sorted(set().union(*(set(rows.L) for _, rows, _ in series)))

```

`all_L` is the sorted list of every L that appears in any series, used for the x axis ticks. Line 98 is blank.

### Chunk 21 (lines 99 to 102)

```python
    fig, (ax_time, ax_rate) = plt.subplots(1, 2, figsize=(10, 4))
    for name, rows, color in series:
        ax_time.plot(rows.L, rows.time_ms, "o-", color=color, label=name)
        ax_rate.plot(rows.L, rows.gflops, "o-", color=color, label=name)
```

Two panels. For each series, plot time against L on the left and GFLOP/s against L on the right, with the
same colour and label. Two separate panels are used instead of one chart with two y axes, which is easy to
misread.

### Chunk 22 (lines 103 to 106)

```python
    ax_time.set(title="Attention time vs sequence length", xlabel="L (tokens)", ylabel="time (ms, log)")
    ax_time.set_yscale("log")
    ax_rate.set(title="Achieved throughput", xlabel="L (tokens)", ylabel="GFLOP/s (log)")
    ax_rate.set_yscale("log")
```

Titles and labels, and log scales on both y axes: times grow like L squared, so a log scale shows all sizes
clearly, and the CPU and GPU throughputs differ by more than a factor of 10.

### Chunk 23 (lines 107 to 110)

```python
    for ax in (ax_time, ax_rate):
        power_of_two_axis(ax, all_L)
    ax_time.legend()

```

Both x axes use the power of two layout with ticks at the measured L values. One legend, on the left panel,
is enough because the colours are the same on both.

### Chunk 24 (lines 111 to 115)

```python
    fig.tight_layout()
    fig.savefig(out_dir / "cpu_vs_gpu.png")
    plt.close(fig)


```

Lay out, save and close the figure. Lines 114 and 115 are blank.

### Chunk 25 (lines 116 to 119)

```python
def comm_bytes(L, d, P):
    return 2 * L * d * BYTES_PER_FLOAT * (P - 1) / P


```

`comm_bytes` is the model's data volume: K and V (2 matrices) of L x d floats, 4 bytes each, of which a rank
receives the (P - 1) / P that it does not own. Lines 118 and 119 are blank.

### Chunk 26 (lines 120 to 123)

```python
def fit_comm_model(p2_rows):
    """Fits comm_ms = alpha + bytes * inv_bw to the P = 2 runs. Returns (alpha_ms, inv_bw_ms_per_byte)."""
    x = np.array([comm_bytes(r.L, r.d, 2) for r in p2_rows.itertuples()])
    y = p2_rows.comm_ms.to_numpy()
```

`fit_comm_model` takes the P = 2 rows. `x` is the number of bytes for each row, `y` the measured `comm_ms`.

### Chunk 27 (lines 124 to 127)

```python
    if len(x) >= 2 and np.ptp(x) > 0:
        inv_bw, alpha = np.polyfit(x, y, 1)
        if alpha >= 0 and inv_bw > 0:
            return alpha, inv_bw
```

With at least two different byte counts, `np.polyfit(x, y, 1)` fits the straight line
y = slope * x + intercept by least squares. The slope is milliseconds per byte (`inv_bw`, that is 1 / BW) and
the intercept is `alpha`. If both are physically sensible (not negative), they are returned.

### Chunk 28 (lines 128 to 131)

```python
    # One point, or a fit with a negative intercept: assume alpha = 0.
    return 0.0, float(x @ y / (x @ x))


```

Otherwise (only one point, or a negative intercept caused by noise), the model assumes `alpha = 0` and fits
only the slope: the least squares slope of a line through the origin is (x . y) / (x . x). Lines 130 and 131
are blank.

### Chunk 29 (lines 132 to 136)

```python
def predict_time(L, d, P, compute_1gpu, alpha, inv_bw):
    comm = 0.0 if P == 1 else alpha + comm_bytes(L, d, P) * inv_bw
    return compute_1gpu / P + comm


```

`predict_time` evaluates the model: no communication at P = 1, otherwise `alpha + bytes / BW`; plus the
1 GPU compute time divided by P. Lines 135 and 136 are blank.

### Chunk 30 (lines 137 to 142)

```python
def plot_mpi_scaling(df, out_dir):
    mpi = df[df.version == "mpi_gpu"].sort_values(["L", "workers"])
    p2 = mpi[mpi.workers == 2]
    if mpi.empty or p2.empty:
        print("mpi_scaling.png skipped: need mpi_gpu runs including P=2")
        return
```

**Chart 3, `mpi_scaling.png`.** Select the mpi_gpu rows sorted by L and GPU count, and the P = 2 rows used
for calibration. Without them the chart is skipped.

### Chunk 31 (lines 143 to 145)

```python
    alpha, inv_bw = fit_comm_model(p2)
    print(f"\nComm model from P=2: alpha = {alpha:.3f} ms, BW = {1.0 / (inv_bw * 1e6):.2f} GB/s")

```

Fit the model and print `alpha` in milliseconds and the bandwidth in GB/s. `inv_bw` is in ms per byte, so
1 / inv_bw is bytes per ms; multiplying by 1000 gives bytes per second and dividing by 10^9 gives GB/s,
which together is 1 / (inv_bw * 10^6). Line 145 is blank.

### Chunk 32 (lines 146 to 149)

```python
    fig, (ax_speed, ax_bars) = plt.subplots(1, 2, figsize=(11, 4.2))
    all_P = sorted(mpi.workers.unique())
    ax_speed.plot(all_P, all_P, "--", color=MUTED, linewidth=1.5, label="ideal")

```

Two panels: the speedup on the left (wider figure to fit the bar labels), and the ideal line (speedup = P).
Line 149 is blank.

### Chunk 33 (lines 150 to 155)

```python
    bar_positions, bar_labels, bar_x = [], [], 0.0
    for (L, rows), color in zip(mpi.groupby("L"), SERIES):
        base = rows[rows.workers == 1]
        if base.empty:
            print(f"L={L}: no P=1 run, skipping")
            continue
```

Bookkeeping for the bar chart (bar positions, their labels, the next x position). Then one loop over the L
values, each with its own colour. The 1 GPU row is the baseline; without it this L is skipped.

### Chunk 34 (lines 156 to 160)

```python
        t1 = base.time_ms.iloc[0]
        compute1 = base.compute_ms.iloc[0]
        d = int(base.d.iloc[0])
        P = rows.workers.to_numpy()
        predicted = np.array([predict_time(L, d, p, compute1, alpha, inv_bw) for p in P])
```

`t1` is the 1 GPU total time and `compute1` its compute time (`T_compute(1 GPU)` in the model). `P` lists the
GPU counts measured for this L, and `predicted` the model time for each of them.

### Chunk 35 (lines 161 to 164)

```python

        ax_speed.plot(P, t1 / rows.time_ms, "o-", color=color, label=f"measured, L={L}")
        ax_speed.plot(P, t1 / predicted, "s:", color=color, label=f"predicted, L={L}")

```

Plot the measured speedup (`t1 / measured time`, solid line with circles) and the predicted speedup
(`t1 / predicted time`, dotted line with squares) in the same colour. Line 164 is blank.

### Chunk 36 (lines 165 to 169)

```python
        for p, measured, pred in zip(P, rows.time_ms, predicted):
            if p > 2:
                err = 100.0 * (pred - measured) / measured
                print(f"L={L} P={p}: predicted {pred:.3f} ms, measured {measured:.3f} ms, error {err:+.1f}%")

```

For every GPU count above 2 (the counts the model was not calibrated on), print the predicted time, the
measured time, and the percent error (positive means the model is too pessimistic, negative too optimistic).
Line 169 is blank.

### Chunk 37 (lines 170 to 175)

```python
        for r in rows.itertuples():
            first = not bar_positions
            ax_bars.bar(bar_x, r.compute_ms, color=BLUE, edgecolor=SURFACE, linewidth=2,
                        label="compute_ms" if first else None)
            ax_bars.bar(bar_x, r.comm_ms, bottom=r.compute_ms, color=ORANGE, edgecolor=SURFACE,
                        linewidth=2, label="comm_ms" if first else None)
```

The stacked bars: for each run, a blue bar of `compute_ms` with an orange bar of `comm_ms` on top of it
(`bottom=` starts the second bar where the first ends). The thin edge in the background colour leaves a
small gap between the two parts. The labels are only added once, so the legend shows each colour once.

### Chunk 38 (lines 176 to 180)

```python
            bar_positions.append(bar_x)
            bar_labels.append(f"P={r.workers}\nL={L}")
            bar_x += 1
        bar_x += 0.5

```

Remember the bar's position and its label (for example "P=2" and "L=4096" on two lines), move one step
right, and after each L leave an extra half step of space between the groups. Line 180 is blank.

### Chunk 39 (lines 181 to 184)

```python
    ax_speed.set(title="Multi-GPU speedup", xlabel="GPUs (MPI ranks)", ylabel="speedup over 1 GPU")
    power_of_two_axis(ax_speed, all_P)
    ax_speed.legend(fontsize=8)

```

Titles, axis labels, the power of two axis and a small legend for the speedup panel. Line 184 is blank.

### Chunk 40 (lines 185 to 190)

```python
    ax_bars.set_xticks(bar_positions)
    ax_bars.set_xticklabels(bar_labels, fontsize=8)
    ax_bars.set(title="Where the time goes", ylabel="time (ms)")
    ax_bars.grid(axis="x", visible=False)
    ax_bars.legend()

```

Labels under the bars, the title and y label of the bar panel, no vertical grid lines (they would cut
through the bars), and the legend. Line 190 is blank.

### Chunk 41 (lines 191 to 195)

```python
    fig.tight_layout()
    fig.savefig(out_dir / "mpi_scaling.png")
    plt.close(fig)


```

Lay out, save and close. Lines 194 and 195 are blank.

### Chunk 42 (lines 196 to 200)

```python
def print_summary(df):
    cols = ["version", "L", "d", "workers", "time_ms", "comm_ms", "compute_ms", "h2d_ms",
            "gflops", "max_abs_err", "status"]
    table = df[cols].sort_values(["version", "L", "workers"])
    print("\nSummary (latest run of each configuration)")
```

`print_summary` selects the CSV columns in their natural order, sorts the rows by version, L and workers,
and prints a heading.

### Chunk 43 (lines 201 to 204)

```python
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}",
                          formatters={"max_abs_err": lambda v: f"{v:.2e}"}))


```

Print the table without the pandas row numbers. Most numbers are shown with 3 decimals, but `max_abs_err`
in scientific notation (for example 1.50e-08), because with 3 decimals it would always show 0.000. Lines 203
and 204 are blank.

### Chunk 44 (lines 205 to 210)

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/results.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

```

`main` reads the options: the CSV file (default `results/results.csv`) and the output folder (default
`results`). Line 210 is blank.

### Chunk 45 (lines 211 to 215)

```python
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    df = load(args.csv)
    print_summary(df)
```

Create the output folder if needed, set the chart style, load the data and print the summary table.

### Chunk 46 (lines 216 to 221)

```python
    plot_omp_scaling(df, out_dir)
    plot_cpu_vs_gpu(df, out_dir)
    plot_mpi_scaling(df, out_dir)
    print(f"\nCharts written to {out_dir}/")


```

Draw the three charts (each one is skipped with a message if its data is missing) and say where they are.
Lines 220 and 221 are blank.

### Chunk 47 (lines 222 to 223)

```python
if __name__ == "__main__":
    main()
```

This standard Python line runs `main()` only when the file is executed as a script, not when it is imported
by another file.

## Questions the professor might ask

1. **How are alpha and BW calibrated?**
   From the two P = 2 runs (L = 4096 and 8192): each gives a (bytes, comm_ms) point, and a least squares line
   through them gives the latency (intercept) and 1 / bandwidth (slope).
2. **Why does the model use the 1 GPU compute time divided by P?**
   The work splits evenly over the ranks (each owns L / P query rows), so ideally compute time drops by P.
   Comparing the measured compute_ms with this shows whether the GPUs stay efficient on smaller pieces.
3. **Why might the prediction at P = 4 be wrong?**
   The model was calibrated inside one node, but P = 4 crosses the network between nodes, which has a
   different latency and bandwidth. A large error is a finding, not a failure: it shows the model must know
   the network topology.
4. **Why keep only the last run of each configuration?**
   Jobs may be rerun after a fix. Keeping the last line means the chart always shows the latest results
   without editing the CSV by hand.
5. **Why log scales in the CPU vs GPU chart?**
   Time grows like L^2 and the versions differ by orders of magnitude; on a linear scale the small values
   would all sit on the x axis.
