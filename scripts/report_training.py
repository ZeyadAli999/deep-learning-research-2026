"""Render the verified three-seed training evidence for the manuscript."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

SEEDS = (17, 41, 83)
METRICS = (
    ("train_loss", "Training", "Cross-entropy"),
    ("validation_loss", "Validation", "Cross-entropy"),
    ("train_accuracy", "Training", "Top-1 accuracy"),
    ("validation_accuracy", "Validation", "Top-1 accuracy"),
    ("lr", "Training schedule", "Learning rate"),
)
PALETTE = ("#0072B2", "#D55E00", "#009E73")
STYLES = ("-", "--", "-.")


def read_inputs(workspace):
    evidence, epochs = {}, {}
    for seed in SEEDS:
        row = json.loads((workspace / f"seed-{seed}-verified.json").read_text(encoding="utf-8"))
        log = workspace / f"seed-{seed}-epochs.jsonl"
        payload = log.read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["artifact_sha256"]["epochs.jsonl"]:
            raise ValueError(f"Seed {seed} epoch log digest differs")
        rows = [json.loads(line) for line in payload.splitlines()]
        if row["identity"]["seed"] != seed or row["completed_epochs"] != 30:
            raise ValueError(f"Seed {seed} evidence is incomplete")
        if [item["epoch"] for item in rows] != list(range(30)) or any(item["seed"] != seed for item in rows):
            raise ValueError(f"Seed {seed} epoch log is incomplete or out of order")
        if row["best"] != max(rows, key=lambda item: item["validation_accuracy"]) or row["final"] != rows[-1]:
            raise ValueError(f"Seed {seed} validation selection does not match the log")
        evidence[seed], epochs[seed] = row, rows
    return evidence, epochs


def read_aggregates(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    evidence = {int(seed): run for seed, run in summary["runs"].items()}
    if set(evidence) != set(SEEDS):
        raise ValueError("Training summary has unexpected seeds")
    epochs = {seed: [] for seed in SEEDS}
    with (directory / "epochs.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            seed = int(row["seed"])
            if seed not in epochs:
                raise ValueError(f"Unexpected seed {seed} in epoch table")
            epochs[seed].append({"epoch": int(row["epoch"]), **{
                key: float(row[key]) for key, _, _ in METRICS
            }})
    for seed, rows in epochs.items():
        if [row["epoch"] for row in rows] != list(range(30)):
            raise ValueError(f"Seed {seed} epoch table is incomplete or out of order")
        selected = max(rows, key=lambda row: row["validation_accuracy"])
        for label, record in (("best", selected), ("final", rows[-1])):
            if any(evidence[seed][label][key] != value for key, value in record.items()):
                raise ValueError(f"Seed {seed} {label} row differs from summary")
    return evidence, epochs


def render(path, evidence, epochs):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .7})
    figure = plt.figure(figsize=(7.05, 4.45), layout="constrained")
    grid = figure.add_gridspec(2, 3)
    positions = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2))
    handles = []
    for (key, title, y_label), position in zip(METRICS, positions, strict=True):
        ax = figure.add_subplot(grid[position])
        for seed, color, style in zip(SEEDS, PALETTE, STYLES, strict=True):
            if key == "lr" and seed != SEEDS[0]:
                continue
            series = [row[key] for row in epochs[seed]]
            color = "#292929" if key == "lr" else color
            line, = ax.plot(range(1, 31), series, color=color, linestyle=style, lw=1.4, label=f"Seed {seed}")
            if key == METRICS[0][0]:
                handles.append(line)
            if key.startswith("validation"):
                best = evidence[seed]["best"]
                ax.plot(best["epoch"] + 1, best[key], marker="o", ms=3.6, mec=color, mfc="white", mew=.9)
        ax.set(title=title, ylabel=y_label, xlabel="Epoch", xlim=(1, 30), xticks=[1, 10, 20, 30])
        ax.grid(axis="y", color="#dddddd", linewidth=.55)
        ax.set_axisbelow(True)
        if "accuracy" in key:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend = figure.add_subplot(grid[1, 2])
    legend.set_axis_off()
    legend.legend(handles=handles, loc="center left", frameon=False)
    figure.savefig(path, metadata={"Title": "CIFAR-10 ResNet-20 training and validation", "CreationDate": None})
    plt.close(figure)


def write_summary(destination, evidence, epochs):
    fields = ("seed", "epoch", "lr", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy",
              "training_seconds", "validation_seconds", "checkpoint_write_seconds", "wall_seconds", "order_sha256")
    with (destination / "epochs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for seed in SEEDS:
            for row, times in zip(epochs[seed], evidence[seed]["timings"], strict=True):
                values = row | times
                writer.writerow({key: values[key] for key in fields})
    aggregates = {}
    for split in ("best", "final"):
        aggregates[split] = {}
        for metric in ("validation_accuracy", "validation_loss"):
            values = [evidence[seed][split][metric] for seed in SEEDS]
            aggregates[split][metric] = {"mean": mean(values), "sample_sd": stdev(values)}
    result = {"runs": {seed: {k: v for k, v in evidence[seed].items() if k != "timings"} for seed in SEEDS},
              "aggregates": aggregates}
    (destination / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--verified-dir", type=Path, help="Private verified run records")
    inputs.add_argument("--aggregate-dir", type=Path, help="Released epochs.csv and summary.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.aggregate_dir:
        evidence, epochs = read_aggregates(args.aggregate_dir)
    else:
        evidence, epochs = read_inputs(args.verified_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    render(args.output / "training-curves.pdf", evidence, epochs)
    if args.verified_dir:
        write_summary(args.output, evidence, epochs)


if __name__ == "__main__":
    main()
