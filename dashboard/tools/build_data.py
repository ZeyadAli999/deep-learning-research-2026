"""Build a dashboard snapshot from allowlisted aggregate research artifacts."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime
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
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Missing or duplicate CSV columns: {name}")
        result = list(reader)
        require(all(None not in row and None not in row.values() for row in result),
                f"Malformed CSV row: {name}")
        return result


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


RELEASE_FILES = {"execution.json", "primary.json", "condition-policies.csv"}
DIAGNOSTIC_FILES = {"calibration-bins.csv", "calibration-events.csv", "oracle-headroom.csv"}
NEW_TYPES = set().union(*FAMILIES.values()) - set(V1_TYPES) - {"gaussian_noise", "shot_noise"}
FORWARDS = 16_200_000


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def require(condition, message):
    if not condition:
        raise ValueError(message)


def approved_release(directory, phase, manifest, trusted_sha):
    require(manifest is not None and sha(trusted_sha),
            "V2 import requires a reviewed manifest and an independently obtained SHA-256")
    payload = manifest.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == trusted_sha, "Untrusted release manifest digest")
    approval = json.loads(payload)
    require(approval["schema"] == 1 and approval["scope"] == "task15-reviewed-official-steward-aggregates"
            and approval["lock_sha256"] == phase["lock_sha256"], "Release is outside the official Task 15 scope")
    stamp = datetime.fromisoformat(approval["reviewed_at"])
    require(stamp.utcoffset() is not None, "Release review timestamp needs a timezone")
    files = approval["files"]
    require(set(files) == RELEASE_FILES, "Unexpected release manifest file set")
    for name, expected in files.items():
        require(sha(expected) and hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected,
                f"Reviewed file digest mismatch: {name}")
    scorer = approval.get("scorer", {})
    require(isinstance(scorer, dict) and scorer.get("status") == "COMPLETE" and sha(scorer.get("receipt_sha256")),
            "Reviewed release must bind the completed scoring receipt")
    return approval


def validated_v2(directory, phase):
    evidence = read_json(directory / "execution.json")
    replay = evidence["independent_replay"]
    score = evidence["score_receipt"]
    lock, pinned = phase["lock_sha256"], phase["lock"]
    require(evidence["lock_sha256"] == replay["lock_sha256"] == score["lock_sha256"] == lock
            and replay["version"] == pinned["version"]
            and replay["scope"] == "v2-independent-unlabeled-replay"
            and replay["conditions_verified"] == 450
            and replay["forwards_verified"] == evidence["planned_forwards"] == FORWARDS
            and replay["seals_sha256"] == evidence["seals_sha256"] and sha(replay["seals_sha256"])
            and sha(replay["matrix_sha256"]) and sha(score["approval_sha256"]) and sha(score["label_sha256"])
            and replay["profile_sha256"] == pinned["steward_runtime_sha256"]
            and replay["replay_sha256"] == pinned["replay_array_sha256"]
            and replay["ids_sha256"] == pinned["ids_sha256"],
            "V2 requires a verified full-matrix execution receipt bound to the registered steward")
    outputs = score["outputs"]
    require(set(outputs) == {"inference-summary.json", "descriptive-summary.json", "chunk-counts.jsonl"}
            and all(sha(value) for value in outputs.values())
            and hashlib.sha256((directory / "primary.json").read_bytes()).hexdigest() == outputs["inference-summary.json"],
            "Primary results do not match the steward score receipt")
    actual = evidence["actual_forwards"]
    require(type(actual) is int and actual >= FORWARDS, "Invalid cache forward accounting")
    segments = evidence["segments"]
    condition_counts = {(m, s): 0 for m in MODELS for s in SEEDS}
    segment_summary = []
    accounted = 0
    for reference, segment in segments.items():
        match = re.fullmatch(r"[a-zA-Z0-9_-]+/aie332-t15-(resnet20|mobilenetv2-05)-(17|41|83)(?:-r1)?/[1-9][0-9]*", reference)
        runtime = segment["runtime"]
        require(match is not None and segment["status"] in {"complete", "deadline"}
                and sha(segment["bundle_sha256"]) and segment["bundle_bytes"] > 0
                and math.isfinite(segment["seconds"]) and segment["seconds"] > 0
                and runtime["profile_sha256"] == pinned["runtime_profile_sha256"]
                and runtime["synthetic_replay_sha256"] == pinned["replay_array_sha256"],
                "Invalid segment receipt identity or runtime")
        sealed, forwards = segment["sealed_conditions"], segment["actual_forwards"]
        require(type(sealed) is int and 0 <= sealed <= 75 and type(forwards) is int
                and forwards >= sealed * 36_000, "Invalid segment accounting")
        condition_counts[match[1], int(match[2])] += sealed
        accounted += forwards
        segment_summary.append(dict(model=match[1], seed=int(match[2]), shards=sealed,
                                    seconds=segment["seconds"], forwards=forwards))
    require(set(condition_counts.values()) == {75} and accounted == actual, "Incomplete six-checkpoint segment coverage")
    gpu, upper = evidence.get("gpu_minutes"), evidence.get("gpu_minutes_upper_bound")
    require((gpu is not None or upper is not None) and all(
        type(v) in (int, float) and 0 <= v <= 90 for v in (gpu, upper) if v is not None)
        and (gpu is None or upper is None or gpu <= upper), "Invalid GPU accounting")
    cells = {}
    for row in rows(directory, "condition-policies"):
        m, c, policy = row["architecture"], row["corruption"], row["policy"]
        s, v, b = (int(row[key]) for key in ("seed", "severity", "budget"))
        key = m, s, c, v, b, policy
        require(key not in cells and float(row["budget_deviation"]) == 0 and float(row["max_abs_chunk_deviation"]) == 0,
                "Duplicate or unmatched V2 policy cell")
        require(row["images"] == "7200" and int(row["logical_passes"]) == 7200 * b,
                "Unexpected logical budget or denominator")
        accuracy, helpful, harmful = (float(row[name]) for name in ("accuracy_pct", "helpful_pct", "harmful_pct"))
        require(all(0 <= value <= 100 for value in (accuracy, helpful, harmful))
                and helpful <= accuracy and harmful <= 100 - accuracy + 1e-10,
                "Invalid V2 accuracy or flip rate")
        for name, pct in zip(("correct_q4", "helpful_q4", "harmful_q4"), (accuracy, helpful, harmful)):
            require(math.isclose(int(row[name]) / 288, pct, abs_tol=1e-10),
                    "V2 percentages must match the steward counts")
        family = next((name.lower() for name, types in FAMILIES.items() if c in types), None)
        stratum = "v1_types" if c in V1_TYPES else "new" if c in NEW_TYPES else "source"
        require(row["family"] == family and row["stratum"] == stratum, "Invalid V2 condition classification")
        cells[key] = dict(model=m, seed=s, corruption=c, severity=v, policy=policy,
                          passes=b, accuracy=accuracy, helpful=helpful, harmful=harmful, deviation=0)
    registered = {(m, s, c, v, b, policy) for m in MODELS for s in SEEDS
                  for ts in FAMILIES.values() for c in ts for v in range(1, 6) for b in range(1, 6)
                  for policy in (("fixed",) if b in (1, 5) else V2_POLICIES if b == 3 else V2_POLICIES[:6])}
    require(cells.keys() == registered, "V2 aggregate policy grid differs from the registration")
    for (m, s, c, v, _, _), cell in cells.items():
        identity = cells[m, s, c, v, 1, "fixed"]["accuracy"]
        require(math.isclose(identity + cell["helpful"] - cell["harmful"], cell["accuracy"], abs_tol=1e-10),
                "Help minus harm must equal accuracy change from identity")

    primary = read_json(directory / "primary.json")
    require(set(primary["effects"]) == set(MODELS), "Expected both registered architecture effects")
    effects = []
    for m in MODELS:
        row = primary["effects"][m]
        seeds, ci, adj = (row[name] for name in ("seed_pp", "ci95", "adjusted_ci97_5"))
        expected = [statistics.mean(cells[m, s, c, v, 3, "benefit"]["accuracy"]
                                   - cells[m, s, c, v, 3, "entropy"]["accuracy"]
                                   for c in NEW_TYPES for v in range(1, 6)) for s in SEEDS]
        require(len(seeds) == 3 and len(ci) == len(adj) == 2
                and all(type(x) in (int, float) and -100 <= x <= 100 for x in (*seeds, *ci, *adj))
                and adj[0] <= ci[0] <= ci[1] <= adj[1]
                and all(math.isclose(x, y, abs_tol=1e-8) for x, y in zip(seeds, expected))
                and math.isclose(row["mean_pp"], statistics.mean(expected), abs_tol=1e-8)
                and math.isclose(row["sample_sd_pp"], statistics.stdev(expected), abs_tol=1e-8)
                and row["positive"] is (adj[0] > 0), "Invalid registered V2 primary effects or intervals")
        effects.append(effect("Signed benefit − entropy rank", m, "pp", row["mean_pp"],
                              row["sample_sd_pp"], seeds, ci, adj))
    require(primary["joint_positive"] is all(row["adjusted"][0] > 0 for row in effects), "Inconsistent joint decision")
    return dict(cells=list(cells.values()), effects=effects, actualForwards=actual, gpuMinutes=gpu,
                gpuUpperBound=upper, segments=segment_summary, verifiedShards=sum(condition_counts.values()))


def diagnostics(directory, approval, cells):
    for name in DIAGNOSTIC_FILES:
        expected = approval["release_files"][name]
        require(sha(expected) and hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected,
                f"Reviewed diagnostic digest mismatch: {name}")
    bins, events, oracle = (rows(directory, name) for name in
                            ("calibration-bins", "calibration-events", "oracle-headroom"))
    grid = {(m, s, c, v) for m in MODELS for s in SEEDS for types in FAMILIES.values()
            for c in types for v in range(1, 6)}

    def index(table, field, values, convert):
        indexed = {(r["architecture"], int(r["seed"]), r["corruption"], int(r["severity"]),
                    convert(r[field])): r for r in table}
        require(len(indexed) == len(table) and indexed.keys() ==
                {(*key, value) for key in grid for value in values}, f"Invalid diagnostic grid: {field}")
        return indexed

    bins = index(bins, "bin", range(10), int)
    events = index(events, "event", ("help", "harm"), str)
    oracle = index(oracle, "budget", range(1, 6), int)
    result = {}
    for model in MODELS:
        keys = sorted(k for k in grid if k[0] == model and k[2] in NEW_TYPES)
        census = len(keys) * 7200
        grouped_bins = []
        for i in range(10):
            group = [bins[(*k, i)] for k in keys]
            count = sum(int(r["count"]) for r in group)
            grouped_bins.append(dict(bin=i, count=count,
                prediction=sum(float(r["score_sum"]) for r in group) / count if count else None,
                outcome=sum(float(r["outcome_sum"]) for r in group) / count if count else None))
        require(sum(r["count"] for r in grouped_bins) == census, "Incorrect reliability census")
        grouped_events = [
            dict(event=event,
                 prevalence=sum(int(events[(*k, event)]["count"]) for k in keys) / census,
                 brier=sum(float(events[(*k, event)]["brier_sum"]) for k in keys) / census)
            for event in ("help", "harm")]
        budgets = []
        for b in range(1, 6):
            ceiling = sum(int(oracle[(*k, b)]["correct"]) for k in keys) * 100 / census
            policy = "fixed" if b in (1, 5) else "benefit"
            actual = statistics.mean(r["accuracy"] for r in cells if r["model"] == model
                                      and r["corruption"] in NEW_TYPES and r["passes"] == b
                                      and r["policy"] == policy)
            require(0 <= ceiling <= 100 and ceiling + 1e-10 >= actual, "Invalid oracle ceiling")
            budgets.append(dict(budget=b, oracle=ceiling, actual=actual, headroom=max(0, ceiling - actual)))
        result[model] = dict(bins=grouped_bins, events=grouped_events, budgets=budgets)
    return result


def v2_data(directory, phase, manifest=None, trusted_sha=None):
    if directory is None:
        require(manifest is None and trusted_sha is None, "Release approval requires an aggregate directory")
        return None
    approval = approved_release(directory, phase, manifest, trusted_sha)
    result = validated_v2(directory, phase)
    return result | {"reviewedAt": approval["reviewed_at"], "manifestSha": trusted_sha,
                     "diagnostics": diagnostics(directory, approval, result["cells"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-aggregates", type=Path)
    parser.add_argument("--reviewed-manifest", type=Path)
    parser.add_argument("--trusted-manifest-sha256")
    parser.add_argument("--output", type=Path, default=ROOT / "dashboard/public/research.json")
    args = parser.parse_args()
    phase = read_json(DOCS / "phase-a.json")
    lock = phase["lock_sha256"]
    try:
        scored = v2_data(args.v2_aggregates, phase, args.reviewed_manifest, args.trusted_manifest_sha256)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Snapshot rejected: {exc}")
    verified = None if scored else read_json(DOCS / "resnet20-17-verified.json")
    if verified and (verified["lock_sha256"] != lock or verified["seals_verified"] != 75):
        raise ValueError("Recorded checkpoint receipt does not match the V2 lock")
    stages = [dict(model=model, seed=seed, status="verified" if scored or (model, seed) == ("resnet20", 17)
                   else "pending") for model in MODELS for seed in SEEDS]
    data = dict(schema=1, snapshot=scored["reviewedAt"] if scored else verified["verified_observed_at"], lock=lock, seeds=SEEDS, families=FAMILIES,
                v1=v1_data(), v2=scored, stages=stages, gpuMinutes=scored["gpuMinutes"] if scored else verified["task_gpu_minutes_meter"],
                gpuUpperBound=scored["gpuUpperBound"] if scored else None,
                v1ActualForwards=sum(int(r["actual_image_view_forwards"]) for r in rows(V1, "cache-computation")),
                v2ActualForwards=scored["actualForwards"] if scored else verified["actual_forwards"],
                runtime=None if scored else dict(seconds=verified["seconds"], gpu=verified["runtime"]["profile"]["gpu"],
                             peakMiB=verified["peak_reserved_bytes"] / 2**20,
                             date=verified["verified_observed_at"],
                             queueSeconds=(datetime.fromisoformat(verified["running_observed_at"]) -
                                           datetime.fromisoformat(verified["submitted_at"])).total_seconds()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(f"Dashboard snapshot contains {len(data['v1']['cells'])} V1 cells, V2 scores {'available' if scored else 'pending'}.")


if __name__ == "__main__":
    main()
