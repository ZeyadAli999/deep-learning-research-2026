"""Read frozen evaluation CSVs and generate editable Beamer plot coordinates."""

import csv
from pathlib import Path


TALK = Path(__file__).resolve().parent
RESULTS = TALK.parent / "results" / "task07"


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def mean_table(filename, keys):
    return {tuple(row[key] for key in keys): float(row["mean"]) for row in read_csv(filename)}


def command(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def main():
    conditions = mean_table("condition-summary.csv", ("condition", "policy", "metric"))
    policies = mean_table("policy-macro.csv", ("policy", "metric"))
    contrasts = {row["effect"]: row for row in read_csv("paired-effects.csv")}
    families = ("motion_blur", "defocus_blur", "jpeg_compression", "pixelate")
    points = (f"{family}-{severity}" for family in families for severity in (2, 4))
    rows = []
    worse = []
    for index, name in enumerate(points):
        clean, noise = (conditions[name, policy, "signed_deviation"]
                        for policy in ("clean_cutoff", "noise_cutoff"))
        rows.append(f"{index}/{clean:.6f}/{noise:.6f}")
        if abs(noise) > abs(clean):
            worse.append(name)
    if worse != ["defocus_blur-2", "pixelate-2"]:
        raise ValueError(f"Unexpected conditions with worse drift: {worse}")

    output = ["% Generated from the accepted TASK 07 aggregate CSVs.\n",
              command("DriftPoints", ",".join(rows))]
    for name, policy in (("Rank", "entropy_rank"), ("Random", "random_expected"),
                         ("Fixed", "fixed_three")):
        if policies[policy, "passes"] != 3:
            raise ValueError(f"{policy} differs from the matched budget")
        output.append(command(f"Acc{name}", f"{100 * policies[policy, 'accuracy']:.3f}"))
        for label, metric in (("Help", "helpful_flip_rate"), ("Harm", "harmful_flip_rate")):
            output.append(command(f"{label}{name}", f"{100 * policies[policy, metric]:.3f}"))
    for name, policy in (("Clean", "clean_cutoff"), ("Noise", "noise_cutoff")):
        output.append(command(f"Pass{name}", f"{policies[policy, 'passes']:.3f}"))
    for name, effect in (("Drift", "budget_drift_reduction"), ("Gain", "accuracy_gain_pp")):
        row = contrasts[effect]
        output.extend(command(f"{name}{label}", f"{float(row[key]):.4f}") for label, key in (
            ("Mean", "mean"), ("Low", "adjusted_ci97_5_low"), ("High", "adjusted_ci97_5_high")))
    (TALK / "results.tex").write_text("".join(output), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
