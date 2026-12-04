"""Render the prespecified, steward-scored evaluation without individual predictions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRIMARY = ("identity", "fixed_three", "fixed_five", "clean_cutoff", "noise_cutoff", "entropy_rank", "random_expected")
MASKS = ("random", "random_complement")
DISPLAY = ("Identity", "Fixed 3", "Fixed 5", "Clean cutoff", "Noise cutoff", "Entropy rank", "Random expected")
METRICS = ("accuracy", "error", "passes", "signed_deviation", "absolute_deviation", "helpful_flip_rate",
           "harmful_flip_rate", "selected_rate")
BLUE, ORANGE = "#0072B2", "#D55E00"


def table(root, filename, columns, rows):
    with (root / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def export(root, scored):
    grid = scored["results"]
    order = scored["paired_inputs"]
    seeds = [str(seed) for seed in order["seeds"]]
    conditions = order["conditions"]

    def cells(policies):
        return ([seed, c, policy, *(grid[seed][c]["policies"][policy][k] for k in METRICS)]
                for seed in seeds for c in conditions for policy in policies)

    table(root, "policy-cells.csv", ("seed", "condition", "policy", *METRICS), cells(PRIMARY))
    table(root, "random-masks.csv", ("seed", "condition", "policy", *METRICS), cells(MASKS))
    metrics = scored["condition_summary"]
    table(root, "condition-summary.csv", ("condition", "policy", "metric", "mean", "sample_sd"),
          ((c, p, k, val["mean"], val["sample_sd"])
           for c in conditions for p in (*PRIMARY, *MASKS) for k, val in metrics[c][p].items()))
    table(root, "entropy-quartiles.csv", ("seed", "condition", "policy", "quartile", "unselected", "errors",
                                        "error_rate"),
          ((seed, c, p, q, rec["count"], rec["errors"], rec["errors"] / rec["count"] if rec["count"] else "")
           for seed in seeds for c in conditions for p, policy in grid[seed][c]["policies"].items()
           for q, rec in enumerate(policy.get("unselected_error_by_entropy_quartile", ()), 1)))
    table(root, "allocated-flips.csv", ("seed", "condition", "policy", "selected_helpful_flips", "selected_harmful_flips"),
          ((seed, c, p, policy["helpful_flips_on_selected"], policy["harmful_flips_on_selected"])
           for seed in seeds for c in conditions for p, policy in grid[seed][c]["policies"].items()
           if "helpful_flips_on_selected" in policy))
    table(root, "family-effects.csv", ("family", "seed", "clean_minus_noise_absolute_budget_drift",
                                      "rank_minus_expected_random_accuracy_pp"),
          ((family, row["seed"], row["budget_drift_reduction"], row["accuracy_gain_pp"])
           for family, group in scored["families"].items() for row in group))
    table(root, "paired-effects.csv", ("effect", "seed_17", "seed_41", "seed_83", "mean", "sample_sd",
                                      "ci95_low", "ci95_high", "adjusted_ci97_5_low", "adjusted_ci97_5_high"),
          ((key, *d["seed_effects"], d["mean"], d["sample_sd"], *d["ci95"], *d["ci97_5"])
           for key, d in scored["paired"].items()))
    macro = {}
    for policy in (*PRIMARY, *MASKS):
        macro[policy] = {}
        for metric in METRICS:
            values = [mean(grid[seed][c]["policies"][policy][metric] for c in conditions) for seed in seeds]
            macro[policy][metric] = {"mean": mean(values), "sample_sd": stdev(values), "seeds": values}
    table(root, "policy-macro.csv", ("policy", "metric", "seed_17", "seed_41", "seed_83", "mean", "sample_sd"),
          ((p, k, *v["seeds"], v["mean"], v["sample_sd"]) for p, row in macro.items() for k, v in row.items()))

    table(root, "cache-computation.csv", ("seed", "condition", "actual_image_view_forwards"),
          ((seed, c, grid[seed][c]["actual_cache_forwards"]) for seed in seeds for c in conditions))
    published = {k: v for k, v in scored.items() if k != "label_sha256"}
    published["policy_macro"] = macro
    (root / "analysis.json").write_text(json.dumps(published, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return macro


def figures(root, scored, macro):
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    grid, order = scored["results"], scored["paired_inputs"]
    seeds = [str(x) for x in order["seeds"]]
    conditions = order["conditions"]
    names = {"motion_blur": "Motion", "defocus_blur": "Defocus", "jpeg_compression": "JPEG", "pixelate": "Pixelate"}
    labels = [f"{names[c.rsplit('-', 1)[0]]} {c[-1]}" for c in conditions]
    x = np.arange(len(conditions))
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.0), layout="constrained")
    for policy, name, shift, color in (("clean_cutoff", "Clean cutoff", -.12, BLUE),
                                       ("noise_cutoff", "Noise cutoff", .12, ORANGE)):
        series = [[grid[s][c]["policies"][policy]["signed_deviation"] for s in seeds] for c in conditions]
        axes[0, 0].errorbar(x + shift, np.mean(series, 1), yerr=np.std(series, 1, ddof=1), fmt="o",
                            label=name, color=color, capsize=2, ms=3.5)
    axes[0, 0].set(title="Threshold transfer", ylabel="Signed drift (passes/image)")
    axes[0, 0].legend(loc="center right", bbox_to_anchor=(.98, .62), frameon=False, fontsize=7)
    differences = [[100*(grid[s][c]["policies"]["entropy_rank"]["accuracy"] -
                         grid[s][c]["policies"]["random_expected"]["accuracy"]) for s in seeds]
                   for c in conditions]
    axes[0, 1].errorbar(x, np.mean(differences, 1), yerr=np.std(differences, 1, ddof=1),
                        fmt="o", color=BLUE, capsize=2, ms=3.5)
    axes[0, 1].set(title="Matched-budget allocation", ylabel="Rank minus random (pp)")
    for ax in axes[0]:
        ax.axhline(0, color=".4", lw=.7)
        ax.set_xticks(x, labels, rotation=35, ha="right")
    y = np.arange(len(PRIMARY))
    for key, caption, shift, color in (("helpful_flip_rate", "Helpful", -.16, BLUE),
                                      ("harmful_flip_rate", "Harmful", .16, ORANGE)):
        axes[1, 0].barh(y+shift, [100*macro[p][key]["mean"] for p in PRIMARY], height=.30, color=color, label=caption)
    axes[1, 0].set(title="Flips relative to identity", xlabel="Images (%)", yticks=y, yticklabels=DISPLAY)
    axes[1, 0].invert_yaxis()
    axes[1, 0].legend(loc="lower right", frameon=False, fontsize=7)
    axes[1, 1].barh(y, [macro[p]["passes"]["mean"] for p in PRIMARY], height=.55, color=BLUE)
    axes[1, 1].axvline(3, color=".4", linestyle="--", lw=.8)
    axes[1, 1].set(title="Logical policy cost", xlabel="Passes/image", yticks=y, yticklabels=DISPLAY)
    axes[1, 1].invert_yaxis()
    fig.savefig(root/"policy-diagnostics.pdf", metadata={"Title":"Locked evaluation diagnostics","CreationDate":None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), layout="constrained")
    for ax, (key, title, unit) in zip(axes, (
            ("budget_drift_reduction", "H1: clean minus noise drift", "Absolute drift reduction (passes/image)"),
            ("accuracy_gain_pp", "H2: rank minus expected random", "Accuracy gain (percentage points)")), strict=True):
        row = scored["paired"][key]
        ax.axvline(0, color=".5", lw=.8, linestyle="--")
        ax.hlines(0, *row["ci97_5"], color=BLUE, lw=1.3, label="Adjusted 97.5% CI")
        ax.hlines(0, *row["ci95"], color=BLUE, lw=3.3, label="95% CI")
        ax.plot(row["mean"], 0, "o", mec=BLUE, mfc="white", ms=5)
        for pos, value in enumerate(reversed(row["seed_effects"]), 1):
            ax.plot(value, pos, "o", color=".35", ms=4)
        ax.set(title=title, xlabel=unit, ylim=(-.55,3.55), yticks=range(4), yticklabels=["Mean","Seed 83","Seed 41","Seed 17"])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, ncols=2)
    fig.savefig(root/"paired-effects.pdf", metadata={"Title":"Prespecified paired effects","CreationDate":None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scored = json.loads(args.scored.read_text(encoding="utf-8"))
    if scored["actual_cache_forwards"] != 288000:
        raise ValueError("Expected the complete locked five-view cache budget")
    args.output.mkdir(parents=True, exist_ok=True)
    figures(args.output, scored, export(args.output, scored))


if __name__ == "__main__":
    main()
