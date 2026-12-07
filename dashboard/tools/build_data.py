"""Build a dashboard snapshot from allowlisted aggregate research artifacts."""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/v2/evidence/task15"
V1 = ROOT / "paper/results/task07"
SEEDS = (17, 41, 83)
MODELS = ("resnet20", "mobilenetv2-05")
FAMILIES = {
    "Noise": ("gaussian_noise", "shot_noise", "impulse_noise"),
    "Blur": ("defocus_blur", "glass_blur", "motion_blur", "zoom_blur"),
    "Weather": ("snow", "frost", "fog", "brightness"),
    "Digital": ("contrast", "elastic_transform", "pixelate", "jpeg_compression"),
}
V1_TYPES = ("motion_blur", "defocus_blur", "pixelate", "jpeg_compression")
V2_POLICIES = ("fixed", "entropy", "random", "confidence", "margin", "benefit", "help_only", "entropy_only")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def effect(name, model, unit, estimate, sd, seeds, ci, adjusted):
    values = [estimate, sd, *seeds, *ci, *adjusted]
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Invalid effect")
    return dict(name=name, model=model, unit=unit, estimate=float(estimate), sd=float(sd),
                seeds=list(map(float, seeds)), ci=list(map(float, ci)), adjusted=list(map(float, adjusted)))


def v1_data():
    cells = []
    for row in rows(V1, "policy-cells"):
        corruption, severity = row["condition"].rsplit("-", 1)
        cells.append(dict(model="resnet20", seed=int(row["seed"]), corruption=corruption, severity=int(severity),
                          policy=row["policy"], passes=float(row["passes"]), accuracy=100 * float(row["accuracy"]),
                          helpful=100 * float(row["helpful_flip_rate"]), harmful=100 * float(row["harmful_flip_rate"]),
                          deviation=float(row["signed_deviation"])))
    effects = []
    for row in rows(V1, "paired-effects"):
        accuracy = row["effect"] == "accuracy_gain_pp"
        effects.append(effect("Entropy rank − expected random" if accuracy else "Clean − noise absolute drift",
                              "resnet20", "pp" if accuracy else "passes/image", row["mean"], row["sample_sd"],
                              [row[f"seed_{seed}"] for seed in SEEDS], [row["ci95_low"], row["ci95_high"]],
                              [row["adjusted_ci97_5_low"], row["adjusted_ci97_5_high"]]))
    return dict(cells=cells, effects=effects)


def v2_data(directory, lock):
    if not directory:
        return None
    evidence = read_json(directory / "execution.json")
    if (evidence["lock_sha256"], evidence["independent_replay"]["conditions_verified"],
            evidence["planned_forwards"]) != (lock, 450, 16_200_000):
        raise ValueError("V2 requires a verified full-matrix execution receipt")
    cells, identities = [], set()
    for row in rows(directory, "condition-policies"):
        model, seed, corruption, severity, policy = (row[name] for name in
            ("architecture", "seed", "corruption", "severity", "policy"))
        budget, seed, severity = int(row["budget"]), int(seed), int(severity)
        identity = model, seed, corruption, severity, budget, policy
        if identity in identities or float(row["budget_deviation"]) or float(row["max_abs_chunk_deviation"]):
            raise ValueError("Duplicate or unmatched V2 policy cell")
        if row["images"] != "7200" or int(row["logical_passes"]) != 7200 * budget:
            raise ValueError("Unexpected logical budget or denominator")
        identities.add(identity)
        cells.append(dict(model=model, seed=seed, corruption=corruption, severity=severity, policy=policy,
                          passes=budget, accuracy=float(row["accuracy_pct"]), helpful=float(row["helpful_pct"]),
                          harmful=float(row["harmful_pct"]), deviation=0))
    conditions = {kind for kinds in FAMILIES.values() for kind in kinds}
    expected = {(m, s, c, v, b) for m in MODELS for s in SEEDS for c in conditions
                for v in range(1, 6) for b in range(1, 6)}
    if {key[:5] for key in identities} != expected or any(not math.isfinite(cell["accuracy"]) for cell in cells):
        raise ValueError("V2 aggregate coverage is incomplete")
    registered = {(*key, policy) for key in expected for policy in (
        ("fixed",) if key[-1] in (1, 5) else V2_POLICIES if key[-1] == 3 else V2_POLICIES[:6])}
    if identities != registered:
        raise ValueError("V2 aggregate policy grid differs from the registration")
    primary = read_json(directory / "primary.json")["effects"]
    effects = [effect("Signed benefit − entropy rank", model, "pp", primary[model]["mean_pp"],
                      primary[model]["sample_sd_pp"], primary[model]["seed_pp"], primary[model]["ci95"],
                      primary[model]["adjusted_ci97_5"]) for model in MODELS]
    return dict(cells=cells, effects=effects, actualForwards=evidence["actual_forwards"],
                gpuMinutes=evidence.get("gpu_minutes"), gpuUpperBound=evidence.get("gpu_minutes_upper_bound"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-aggregates", type=Path)
    parser.add_argument("--v2-observed-queue", action="store_true",
                        help="Include the two December 7 directly observed queued jobs in this snapshot.")
    parser.add_argument("--output", type=Path, default=ROOT / "dashboard/public/research.json")
    args = parser.parse_args()
    phase = read_json(DOCS / "phase-a.json")
    verified = read_json(DOCS / "resnet20-17-verified.json")
    lock = phase["lock_sha256"]
    if verified["lock_sha256"] != lock or verified["seals_verified"] != 75:
        raise ValueError("Recorded checkpoint receipt does not match the V2 lock")
    scored = v2_data(args.v2_aggregates, lock)
    stages = [dict(model=model, seed=seed, status="verified" if scored or (model, seed) == ("resnet20", 17)
                   else "queued" if args.v2_observed_queue and (model, seed) in (("resnet20", 41), ("mobilenetv2-05", 17))
                   else "pending") for model in MODELS for seed in SEEDS]
    data = dict(schema=1, snapshot="2026-12-07", lock=lock, seeds=SEEDS, families=FAMILIES,
                v1=v1_data(), v2=scored, stages=stages, gpuMinutes=scored["gpuMinutes"] if scored else verified["task_gpu_minutes_meter"],
                gpuUpperBound=scored["gpuUpperBound"] if scored else None,
                v1ActualForwards=sum(int(r["actual_image_view_forwards"]) for r in rows(V1, "cache-computation")),
                v2ActualForwards=scored["actualForwards"] if scored else verified["actual_forwards"],
                runtime=dict(seconds=verified["seconds"], gpu=verified["runtime"]["profile"]["gpu"],
                             peakMiB=verified["peak_reserved_bytes"] / 2**20,
                             date=verified["verified_observed_at"]), queueObserved=args.v2_observed_queue)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Dashboard snapshot contains {len(data['v1']['cells'])} V1 cells, V2 scores {'available' if scored else 'pending'}.")


if __name__ == "__main__":
    main()
