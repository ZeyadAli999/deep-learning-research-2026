"""Check the locked aggregates and generate the paper's numbers and table rows."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
SEEDS = (17, 41, 83)
POLICIES = {
    "identity": "Identity", "fixed_three": "Fixed three", "fixed_five": "Fixed five",
    "clean_cutoff": "Clean cutoff", "noise_cutoff": "Noise cutoff",
    "entropy_rank": "Entropy rank", "random_expected": "Expected random",
}
CONDITIONS = {"motion_blur": "Motion blur", "defocus_blur": "Defocus blur",
              "jpeg_compression": "JPEG compression", "pixelate": "Pixelation"}


def read(relative):
    return json.loads((PAPER / "results" / relative).read_text(encoding="utf-8"))


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Evidence mismatch: {a} != {b}")


def cmd(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}"


def rows(name, values):
    data = "\n".join(" & ".join(row) + r" \\" for row in values)
    return rf"\newcommand{{\{name}}}{{" + "\n" + data + "\n}"


def interval(value):
    return f"[{value[0]:.4f}, {value[1]:.4f}]"


def main():
    train = read("task06/summary.json")
    scored = read("task07/analysis.json")
    spec = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    source = scored["paired_inputs"]
    by_seed = train["runs"]
    with (PAPER / "results/task06/epochs.csv").open(newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    assert spec["seeds"] == source["seeds"] == list(SEEDS)
    assert source["chunk_size"] == spec["chunk_size"] == 120
    assert source["conditions"] == [f"{c}-{s}" for c in spec["corruptions"] for s in spec["severities"]]
    assert len(epochs) == len(SEEDS) * spec["epochs"] == 90
    val = []
    for seed in SEEDS:
        run = by_seed[str(seed)]
        selected = run["best"]
        log = [row for row in epochs if int(row["seed"]) == seed]
        assert [int(row["epoch"]) for row in log] == list(range(spec["epochs"]))
        best = max(log, key=lambda row: float(row["validation_accuracy"]))
        assert int(best["epoch"]) == selected["epoch"]
        close(float(best["validation_accuracy"]), selected["validation_accuracy"])
        close(float(best["validation_loss"]), selected["validation_loss"])
        cut = run["validation_cutoffs"]
        assert cut["clean_validation_rate"] == cut["noise_validation_rate"] == .5
        val.append((str(seed), str(selected["epoch"] + 1), f"{100*selected['validation_accuracy']:.2f}",
                    f"{cut['clean']:.4f}", f"{cut['noise']:.4f}"))

    vals = [by_seed[str(s)]["best"]["validation_accuracy"] for s in SEEDS]
    val_stat = train["aggregates"]["best"]["validation_accuracy"]
    close(mean(vals), val_stat["mean"])
    close(stdev(vals), val_stat["sample_sd"])
    chunks = spec["test_subset"] // spec["chunk_size"]
    passes = source["policies"]
    actual = scored["actual_cache_forwards"]
    assert actual == len(SEEDS) * len(source["conditions"]) * spec["test_subset"] * 5
    total = spec["test_subset"]
    grid = scored["results"]
    for i, seed in enumerate(SEEDS):
        for j, condition in enumerate(source["conditions"]):
            cell = grid[str(seed)][condition]
            assert cell["actual_cache_forwards"] == total * 5
            for p, name in enumerate(passes):
                correct, cost = source["correct"][i][j][p], source["logical_forwards"][i][j][p]
                assert len(correct) == len(cost) == chunks
                close(sum(correct)/total, cell["policies"][name]["accuracy"])
                close(sum(cost)/total, cell["policies"][name]["passes"])
                if name in ("fixed_three", "entropy_rank", "random", "random_complement"):
                    assert all(value == 360 for value in cost)
            identity = cell["policies"]["identity"]["accuracy"]
            for metrics in cell["policies"].values():
                close(metrics["accuracy"] - identity, metrics["helpful_flip_rate"] - metrics["harmful_flip_rate"])

    macro = scored["policy_macro"]
    for key in POLICIES:
        for measure in ("passes", "accuracy", "helpful_flip_rate", "harmful_flip_rate",
                        "signed_deviation", "absolute_deviation"):
            samples = [mean(grid[str(s)][c]["policies"][key][measure] for c in source["conditions"]) for s in SEEDS]
            close(mean(samples), macro[key][measure]["mean"])
            close(stdev(samples), macro[key][measure]["sample_sd"])

    h1 = scored["paired"]["budget_drift_reduction"]
    h2 = scored["paired"]["accuracy_gain_pp"]
    for i, seed in enumerate(SEEDS):
        cells = [grid[str(seed)][c]["policies"] for c in source["conditions"]]
        close(h1["seed_effects"][i], mean(q["clean_cutoff"]["absolute_deviation"] -
                                          q["noise_cutoff"]["absolute_deviation"] for q in cells))
        close(h2["seed_effects"][i], 100*mean(q["entropy_rank"]["accuracy"] -
                                              q["random_expected"]["accuracy"] for q in cells))
    for contrast in (h1, h2):
        close(contrast["mean"], mean(contrast["seed_effects"]))
        close(contrast["sample_sd"], stdev(contrast["seed_effects"]))
        assert contrast["ci97_5"][0] < contrast["ci95"][0] < contrast["mean"]
        assert contrast["mean"] < contrast["ci95"][1] < contrast["ci97_5"][1]
    primary = [(f"Seed {seed}", f"{h1['seed_effects'][i]:.4f}", f"{h2['seed_effects'][i]:.4f}")
               for i, seed in enumerate(SEEDS)]
    primary.append(("Mean $\\pm$ SD",
                    f"{h1['mean']:.4f} $\\pm$ {h1['sample_sd']:.4f}",
                    f"{h2['mean']:.4f} $\\pm$ {h2['sample_sd']:.4f}"))
    primary.extend([(label, interval(h1[key]), interval(h2[key]))
                    for label, key in ((r"95\% CI", "ci95"), (r"Adj. 97.5\% CI", "ci97_5"))])
    policy_rows = []
    for key, label in POLICIES.items():
        row = macro[key]
        policy_rows.append((
            label, f"{row['passes']['mean']:.3f}", f"{row['signed_deviation']['mean']:+.3f}",
            f"{100*row['accuracy']['mean']:.3f} $\\pm$ {100*row['accuracy']['sample_sd']:.3f}",
            f"{100*row['helpful_flip_rate']['mean']:.3f}", f"{100*row['harmful_flip_rate']['mean']:.3f}",
        ))

    def metric(key, measure):
        return macro[key][measure]["mean"]

    conditions = []
    effects = []
    for c in source["conditions"]:
        name, severity = c.rsplit("-", 1)
        row = scored["condition_summary"][c]
        rank_gain = 100 * (row["entropy_rank"]["accuracy"]["mean"] - row["random_expected"]["accuracy"]["mean"])
        effects.append(rank_gain)
        conditions.append((f"{CONDITIONS[name]} {severity}",
                           f"{row['clean_cutoff']['signed_deviation']['mean']:+.3f}",
                           f"{row['noise_cutoff']['signed_deviation']['mean']:+.3f}", f"{rank_gain:+.3f}"))
    quartiles = []
    for i in range(4):
        q = [grid[str(seed)][c]["policies"]["entropy_rank"]["unselected_error_by_entropy_quartile"][i]
             for seed in SEEDS for c in source["conditions"]]
        count = sum(item["count"] for item in q)
        quartiles.append(100*sum(item["errors"] for item in q)/count if count else None)
    assert quartiles[-1] is None
    changed = {c: tuple(scored["condition_summary"][c][p]["absolute_deviation"]["mean"]
                        for p in ("clean_cutoff", "noise_cutoff")) for c in source["conditions"]}
    assert {c for c, (clean, noise) in changed.items() if clean < noise} == {"defocus_blur-2", "pixelate-2"}

    numbers = {
        "HOneMean": f"{h1['mean']:.4f}", "HOneAdj": interval(h1["ci97_5"]),
        "HTwoMean": f"{h2['mean']:.4f}", "HTwoAdj": interval(h2["ci97_5"]),
        "NoisePass": f"{metric('noise_cutoff', 'passes'):.3f}", "CleanPass": f"{metric('clean_cutoff', 'passes'):.3f}",
        "NoiseSigned": f"{metric('noise_cutoff', 'signed_deviation'):+.3f}",
        "CleanSigned": f"{metric('clean_cutoff', 'signed_deviation'):+.3f}",
        "RankAcc": f"{100*metric('entropy_rank','accuracy'):.3f}",
        "RandomAcc": f"{100*metric('random_expected','accuracy'):.3f}",
        "FixedThreeAcc": f"{100*metric('fixed_three','accuracy'):.3f}",
        "RankBelowFixed": f"{100*(metric('fixed_three','accuracy')-metric('entropy_rank','accuracy')):.3f}",
        "RankHelp": f"{100*metric('entropy_rank','helpful_flip_rate'):.3f}",
        "RankHarm": f"{100*metric('entropy_rank','harmful_flip_rate'):.3f}",
        "RandomHelp": f"{100*metric('random_expected','helpful_flip_rate'):.3f}",
        "RandomHarm": f"{100*metric('random_expected','harmful_flip_rate'):.3f}",
        "DefocusBefore": f"{changed['defocus_blur-2'][0]:.3f}", "DefocusAfter": f"{changed['defocus_blur-2'][1]:.3f}",
        "PixelBefore": f"{changed['pixelate-2'][0]:.3f}", "PixelAfter": f"{changed['pixelate-2'][1]:.3f}",
        "GainMin": f"{min(effects):.3f}", "GainMax": f"{max(effects):.3f}",
        "QuartileOne": f"{quartiles[0]:.2f}", "QuartileTwo": f"{quartiles[1]:.2f}", "QuartileThree": f"{quartiles[2]:.2f}",
        "ValMean": f"{100*val_stat['mean']:.2f}", "ValSD": f"{100*val_stat['sample_sd']:.4f}",
        "TrainMinutes": f"{sum(run['wall_seconds'] for run in by_seed.values())/60:.2f}",
        "CacheForwards": f"{actual:,}".replace(",", "{,}"),
        "EvalLock": scored["lock_sha256"],
    }
    parts = ["% Generated by scripts/build_paper_tables.py from locked evidence."]
    parts.extend(cmd(key, value) for key, value in numbers.items())
    parts.extend((rows("ValidationRows", val), rows("PrimaryRows", primary),
                  rows("PolicyRows", policy_rows), rows("ConditionRows", conditions)))
    (PAPER / "results-tables.tex").write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")
    print("Verified 90 training rows, 24 seed-condition caches, policy budgets, flip identities and both paired effects.")


if __name__ == "__main__":
    main()
