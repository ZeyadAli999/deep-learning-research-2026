
"""Isolated Task 15 schema fixtures. The official loader requires external approval."""
import csv
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from build_data import FAMILIES, MODELS, NEW_TYPES, SEEDS, V1_TYPES, V2_POLICIES, validated_v2, v1_data, v2_data

LOCK = "1" * 64
DIGEST = "2" * 64
PHASE = {"lock_sha256": LOCK, "lock": dict(version="aie332-v2/1", steward_runtime_sha256=DIGEST,
    runtime_profile_sha256=DIGEST, ids_sha256=DIGEST, replay_array_sha256=DIGEST)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def write(self, name, value):
        (self.path / name).write_text(json.dumps(value), encoding="utf-8")

    def fixture(self):
        kinds = {kind: family.lower() for family, types in FAMILIES.items() for kind in types}
        grid = itertools.product(MODELS, SEEDS, kinds, range(1, 6), range(1, 6))
        keys = ("architecture", "seed", "corruption", "severity", "budget", "policy", "images",
                "accuracy_pct", "helpful_pct", "harmful_pct", "budget_deviation",
                "max_abs_chunk_deviation", "logical_passes", "correct_q4", "helpful_q4", "harmful_q4",
                "family", "stratum")
        self.cells = self.path / "condition-policies.csv"
        with self.cells.open("w", newline="", encoding="utf-8") as sink:
            writer = csv.writer(sink)
            writer.writerow(keys)
            for m, s, c, v, b in grid:
                policies = ("fixed",) if b in (1, 5) else V2_POLICIES if b == 3 else V2_POLICIES[:6]
                for policy in policies:
                    help_rate = int(b > 1)
                    accuracy = 60 + help_rate
                    writer.writerow((m,s,c,v,b,policy,7200,accuracy,help_rate,0,0,0,7200*b,accuracy*288,
                                     288*help_rate,0,kinds[c],"new" if c in NEW_TYPES else "v1_types" if c in V1_TYPES else "source"))
        self.primary = {"effects": {m: dict(mean_pp=0, sample_sd_pp=0, seed_pp=[0,0,0],
                             ci95=[0,0], adjusted_ci97_5=[0,0], positive=False) for m in MODELS},
                        "joint_positive": False}
        self.write_primary()

    def write_primary(self):
        self.write("primary.json", self.primary)
        self.write("execution.json", dict(lock_sha256=LOCK, planned_forwards=16_200_000,
            actual_forwards=16_200_000, gpu_minutes=25, seals_sha256=DIGEST,
            segments={f"fixture/aie332-t15-{m}-{s}/2": dict(
                status="complete", bundle_sha256=DIGEST, bundle_bytes=120, seconds=30,
                sealed_conditions=75, actual_forwards=2_700_000,
                runtime=dict(profile_sha256=DIGEST, synthetic_replay_sha256=DIGEST)) for m in MODELS for s in SEEDS},
            independent_replay=dict(version="aie332-v2/1", lock_sha256=LOCK, conditions_verified=450,
                forwards_verified=16_200_000, scope="v2-independent-unlabeled-replay", seals_sha256=DIGEST,
                matrix_sha256=DIGEST, ids_sha256=DIGEST, profile_sha256=DIGEST, replay_sha256=DIGEST),
            score_receipt=dict(lock_sha256=LOCK, approval_sha256=DIGEST, label_sha256=DIGEST,
                outputs={"inference-summary.json":sha(self.path/"primary.json"),
                         "descriptive-summary.json":DIGEST,"chunk-counts.jsonl":DIGEST})))

    def test_v1_reference_cells_and_effect(self):
        data = v1_data()
        self.assertEqual(len(data["cells"]), 168)
        self.assertAlmostEqual(data["effects"][0]["estimate"], 0.6388888888888897)

    def test_requires_full_matrix_verification(self):
        self.fixture()
        path = self.path / "execution.json"
        evidence = json.loads(path.read_text())
        evidence["independent_replay"]["conditions_verified"] = 449
        self.write(path.name, evidence)
        with self.assertRaisesRegex(ValueError, "full-matrix"):
            validated_v2(self.path, PHASE)

    def test_synthetic_fixture_has_production_schema_but_no_production_approval(self):
        self.fixture()
        result = validated_v2(self.path, PHASE)
        self.assertEqual(len(result["cells"]), 9900)
        self.assertEqual(len(result["effects"]), 2)
        self.assertEqual(len(result["segments"]), 6)
        self.assertEqual(result["verifiedShards"], 450)
        with self.assertRaisesRegex(ValueError, "independently obtained"):
            v2_data(self.path, PHASE)
        self.manifest("synthetic")
        with self.assertRaisesRegex(ValueError, "official Task 15"):
            v2_data(self.path, PHASE, self.path/"review.json", sha(self.path/"review.json"))

    def test_rejects_missing_duplicate_and_out_of_range_cells(self):
        self.fixture()
        lines = self.cells.read_text().splitlines()
        for changed, error in [(lines[:-1],"policy grid"), (lines+[lines[-1]],"Duplicate")]:
            self.cells.write_text("\n".join(changed)+"\n")
            with self.assertRaisesRegex(ValueError, error):
                validated_v2(self.path, PHASE)
        for value in ["NaN", "101"]:
            row = lines[-1].split(",")
            row[9] = value
            self.cells.write_text("\n".join(lines[:-1]+[",".join(row)])+"\n")
            with self.assertRaisesRegex(ValueError, "flip rate"):
                validated_v2(self.path, PHASE)

    def test_rejects_malformed_intervals_and_primary_receipt_mismatch(self):
        self.fixture()
        model = self.primary["effects"][MODELS[0]]
        model["ci95"] = [0, -1]
        self.write_primary()
        with self.assertRaisesRegex(ValueError, "intervals"):
            validated_v2(self.path, PHASE)
        self.write("primary.json", {})
        with self.assertRaisesRegex(ValueError, "score receipt"):
            validated_v2(self.path, PHASE)

    def manifest(self, scope):
        self.write("review.json", dict(schema=1, scope=scope, lock_sha256=LOCK,
            reviewed_at="2026-12-08T00:00:00+02:00", files={n:sha(self.path/n)
                 for n in ("execution.json","primary.json","condition-policies.csv")}))

    def test_requires_independent_manifest_pin_and_rejects_tampered_bytes(self):
        self.fixture()
        self.manifest("task15-reviewed-official-steward-aggregates")
        manifest = self.path / "review.json"
        with self.assertRaisesRegex(ValueError, "Untrusted release"):
            v2_data(self.path, PHASE, manifest, DIGEST)
        self.write("primary.json", {})
        with self.assertRaisesRegex(ValueError, "Reviewed file digest"):
            v2_data(self.path, PHASE, manifest, sha(manifest))

    def test_rejects_a_review_manifest_without_a_completed_scorer(self):
        self.fixture()
        self.manifest("task15-reviewed-official-steward-aggregates")
        approval = self.path / "review.json"
        draft = json.loads(approval.read_text())
        draft["scorer"] = {"status": "CANCEL_ACKNOWLEDGED", "receipt_sha256": DIGEST}
        self.write(approval.name, draft)
        with self.assertRaisesRegex(ValueError, "completed scoring receipt"):
            v2_data(self.path, PHASE, approval, sha(approval))

    def test_rejects_changed_reviewed_diagnostics(self):
        self.fixture()
        self.manifest("task15-reviewed-official-steward-aggregates")
        approval = self.path / "review.json"
        draft = json.loads(approval.read_text())
        draft["scorer"] = {"status": "COMPLETE", "receipt_sha256": DIGEST}
        draft["release_files"] = {name: DIGEST for name in
                                  ("calibration-bins.csv", "calibration-events.csv", "oracle-headroom.csv")}
        for name in draft["release_files"]:
            (self.path / name).write_bytes(b"tampered")
        self.write(approval.name, draft)
        with self.assertRaisesRegex(ValueError, "Reviewed diagnostic digest mismatch"):
            v2_data(self.path, PHASE, approval, sha(approval))


if __name__ == "__main__":
    unittest.main()
