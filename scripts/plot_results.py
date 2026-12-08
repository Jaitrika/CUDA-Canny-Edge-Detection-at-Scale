#!/usr/bin/env python3
"""Draws the benchmark charts from the CSVs that run.sh writes.

Reads results/csv/*.csv and writes PNG charts to results/charts/ plus small
summary tables (results/csv/summary_*.csv) that hold the exact numbers each
chart shows. A chart whose input CSV is missing is skipped, never faked.

Charts:
  time_vs_size.png       CPU vs GPU median time per image size (log-log)
  stage_breakdown.png    share of GPU time per stage, per image size
  blur_variants.png      GPU blur time: naive vs separable vs shared
  throughput_streams.png megapixels/s for 1, 2, 4, 8 streams
  block_size.png         total GPU time per thread block size
"""

import argparse
import csv
import pathlib
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (validated: adjacent CVD and
# normal-vision separation pass on a white surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"

STAGES = ["gray", "blur", "sobel", "nms", "hysteresis", "transfer"]


def style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 120,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def read_csv(path):
    """Returns the rows of `path` as dicts, or None if it does not exist."""
    if not path.exists():
        print(f"[plot] skip: {path} not found")
        return None
    with path.open() as handle:
        return list(csv.DictReader(handle))


def num(value):
    """CSV value to float; "NA" or empty becomes None."""
    if value in (None, "", "NA"):
        return None
    return float(value)


def size_key(row):
    return (int(row["width"]), int(row["height"]))


def size_label(key):
    names = {(1920, 1080): "1080p", (3840, 2160): "4K", (7680, 4320): "8K"}
    return names.get(key, f"{key[0]}x{key[1]}")


def median_by_size(rows, field):
    """{(w, h): median of `field` over the images of that size}."""
    groups = {}
    for row in rows:
        value = num(row[field])
        if value is not None:
            groups.setdefault(size_key(row), []).append(value)
    return {k: statistics.median(v) for k, v in sorted(
        groups.items(), key=lambda item: item[0][0] * item[0][1])}


def write_table(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[plot] wrote {path}")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"[plot] wrote {path}")


def bar_labels(ax, bars, fmt):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(fmt(height), (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8, color=TEXT)


def chart_time_vs_size(csv_dir, out_dir):
    cpu = read_csv(csv_dir / "a_cpu.csv")
    gpu = read_csv(csv_dir / "a_gpu.csv")
    if cpu is None or gpu is None:
        return
    cpu_ms = median_by_size(cpu, "total_ms")
    gpu_ms = median_by_size(gpu, "total_ms")
    mismatch = {}
    for row in gpu:
        value = num(row["mismatch_pct"])
        if value is not None:
            key = size_key(row)
            mismatch[key] = max(mismatch.get(key, 0.0), value)
    sizes = [k for k in cpu_ms if k in gpu_ms]
    table = []
    for key in sizes:
        table.append([size_label(key), key[0] * key[1] / 1e6, cpu_ms[key],
                      gpu_ms[key], cpu_ms[key] / gpu_ms[key],
                      mismatch.get(key, "NA")])
    write_table(csv_dir / "summary_size.csv",
                ["size", "megapixels", "cpu_ms", "gpu_ms", "speedup",
                 "max_mismatch_pct"], table)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    mpix = [k[0] * k[1] / 1e6 for k in sizes]
    for name, data, color in (("CPU (1 thread)", cpu_ms, SERIES[0]),
                              ("GPU", gpu_ms, SERIES[1])):
        values = [data[k] for k in sizes]
        ax.plot(mpix, values, color=color, marker="o", markersize=7,
                label=name)
    for x, key in zip(mpix, sizes):
        ax.annotate(f"{cpu_ms[key] / gpu_ms[key]:.0f}x",
                    (x, gpu_ms[key]), xytext=(0, -14),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=TEXT_2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(mpix)
    ax.set_xticklabels([size_label(k) for k in sizes], rotation=30,
                       ha="right")
    ax.minorticks_off()
    ax.set_xlabel("image size")
    ax.set_ylabel("median time per image (ms, log)")
    ax.set_title("CPU vs GPU time by image size (labels: speedup)")
    ax.legend(loc="upper left")
    ax.margins(x=0.15)
    save(fig, out_dir / "time_vs_size.png")


def chart_stage_breakdown(csv_dir, out_dir):
    gpu = read_csv(csv_dir / "a_gpu.csv")
    if gpu is None:
        return
    per_stage = {s: median_by_size(gpu, f"{s}_ms") for s in STAGES}
    sizes = [k for k in per_stage["gray"]
             if all(k in per_stage[s] for s in STAGES)]
    if not sizes:
        print("[plot] skip stage breakdown: no per-stage times")
        return
    write_table(csv_dir / "summary_stages.csv",
                ["size"] + [f"{s}_ms" for s in STAGES],
                [[size_label(k)] + [per_stage[s][k] for s in STAGES]
                 for k in sizes])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(sizes))
    bottom = [0.0] * len(sizes)
    for stage, color in zip(STAGES, SERIES):
        totals = [sum(per_stage[s][k] for s in STAGES) for k in sizes]
        share = [100 * per_stage[stage][k] / t for k, t in zip(sizes, totals)]
        ax.bar(x, share, bottom=bottom, color=color, width=0.6,
               edgecolor="white", linewidth=2, label=stage)
        bottom = [b + s for b, s in zip(bottom, share)]
    for i, key in enumerate(sizes):
        total = sum(per_stage[s][key] for s in STAGES)
        ax.annotate(f"{total:.2f} ms", (i, 100), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8,
                    color=TEXT)
    ax.set_xticks(list(x))
    ax.set_xticklabels([size_label(k) for k in sizes])
    ax.set_ylim(0, 108)
    ax.set_ylabel("share of GPU time (%)")
    ax.set_title("Where GPU time goes, per stage (label: total)")
    # Legend top to bottom in the same order as the stack.
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    save(fig, out_dir / "stage_breakdown.png")


def chart_blur_variants(csv_dir, out_dir):
    rows = read_csv(csv_dir / "b_blur.csv")
    if rows is None:
        return
    variants = ["naive", "separable", "shared"]
    data = {v: median_by_size([r for r in rows if r["blur"] == v], "blur_ms")
            for v in variants}
    sizes = [k for k in data["naive"] if all(k in data[v] for v in variants)]
    if not sizes:
        print("[plot] skip blur chart: no rows")
        return
    write_table(csv_dir / "summary_blur.csv",
                ["size"] + [f"{v}_ms" for v in variants],
                [[size_label(k)] + [data[v][k] for v in variants]
                 for k in sizes])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.27
    for i, (variant, color) in enumerate(zip(variants, SERIES)):
        xs = [j + (i - 1) * width for j in range(len(sizes))]
        ax.bar(xs, [data[variant][k] for k in sizes], width=width,
               color=color, edgecolor="white", linewidth=2, label=variant)
    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([size_label(k) for k in sizes])
    ax.set_ylabel("median blur time (ms, log)")
    ax.set_title("GPU Gaussian blur: naive vs separable vs shared memory")
    ax.legend(loc="upper left")
    save(fig, out_dir / "blur_variants.png")


def chart_streams(csv_dir, out_dir):
    rows = read_csv(csv_dir / "c_streams_throughput.csv")
    if rows is None:
        return
    rows.sort(key=lambda r: int(r["streams"]))
    streams = [r["streams"] for r in rows]
    mpix_s = [float(r["mpix_per_s"]) for r in rows]
    write_table(csv_dir / "summary_streams.csv",
                ["streams", "images_processed", "megapixels", "wall_ms",
                 "mpix_per_s"],
                [[r["streams"], r["images"], r["megapixels"], r["wall_ms"],
                  r["mpix_per_s"]] for r in rows])

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(streams, mpix_s, color=SERIES[0], width=0.6)
    bar_labels(ax, bars, lambda v: f"{v:.0f}")
    ax.set_xlabel("CUDA streams (one host thread each)")
    ax.set_ylabel("throughput (megapixels/s)")
    ax.set_title("Batch throughput vs number of streams")
    ax.margins(y=0.12)
    save(fig, out_dir / "throughput_streams.png")


def chart_block(csv_dir, out_dir):
    rows = read_csv(csv_dir / "d_block.csv")
    if rows is None:
        return
    order = []
    totals = {}
    for row in rows:
        block = row["block"]
        if block not in totals:
            order.append(block)
            totals[block] = 0.0
        totals[block] += num(row["total_ms"]) or 0.0
    write_table(csv_dir / "summary_block.csv",
                ["block", "sum_of_median_total_ms"],
                [[b, totals[b]] for b in order])

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(order, [totals[b] for b in order], color=SERIES[0],
                  width=0.6)
    bar_labels(ax, bars, lambda v: f"{v:.0f}")
    ax.set_xlabel("thread block (W x H)")
    ax.set_ylabel("sum of per-image median times (ms)")
    ax.set_title("GPU time over all images by block size")
    ax.margins(y=0.12)
    save(fig, out_dir / "block_size.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv-dir", default="results/csv")
    parser.add_argument("--out", default="results/charts")
    args = parser.parse_args()
    csv_dir = pathlib.Path(args.csv_dir)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    style()
    chart_time_vs_size(csv_dir, out_dir)
    chart_stage_breakdown(csv_dir, out_dir)
    chart_blur_variants(csv_dir, out_dir)
    chart_streams(csv_dir, out_dir)
    chart_block(csv_dir, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
