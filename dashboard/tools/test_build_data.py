"""Synthetic aggregate adapter regression tests. No target files are used."""
import csv
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from build_data import FAMILIES, MODELS, SEEDS, V2_POLICIES, v1_data, v2_data


class AdapterTests(unittest.TestCase):
    def test_v1_reference_cells_and_effect(self):
        data = v1_data()
        self.assertEqual(len(data["cells"]), 168)
        self.assertAlmostEqual(data["effects"][0]["estimate"], 0.6388888888888897)

    def test_requires_verification_before_loading_aggregate_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "execution.json").write_text(json.dumps({
                "lock_sha256": "frozen", "planned_forwards": 16_200_000,
                "independent_replay": {"conditions_verified": 449},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "full-matrix"):
                v2_data(path, "frozen")

    def test_synthetic_full_matrix_uses_identical_production_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            kinds = [kind for family in FAMILIES.values() for kind in family]
            grid = itertools.product(MODELS, SEEDS, kinds, range(1, 6), range(1, 6))
            keys = ("architecture", "seed", "corruption", "severity", "budget", "policy", "images",
                    "accuracy_pct", "helpful_pct", "harmful_pct", "budget_deviation",
                    "max_abs_chunk_deviation", "logical_passes")
            cells = path / "condition-policies.csv"
            with cells.open("w", newline="", encoding="utf-8") as sink:
                writer = csv.writer(sink)
                writer.writerow(keys)
                for m, s, c, v, b in grid:
                    policies = ("fixed",) if b in (1, 5) else V2_POLICIES if b == 3 else V2_POLICIES[:6]
                    for policy in policies:
                        writer.writerow((m, s, c, v, b, policy, 7200, 60, 2, 1, 0, 0, 7200 * b))
            (path / "execution.json").write_text(json.dumps({
                "lock_sha256": "frozen", "planned_forwards": 16_200_000, "actual_forwards": 16_200_000,
                "independent_replay": {"conditions_verified": 450}, "gpu_minutes": 25,
            }), encoding="utf-8")
            (path / "primary.json").write_text(json.dumps({"effects": {model: {
                "mean_pp": 0.2, "sample_sd_pp": 0.1, "seed_pp": [0.2, 0.1, 0.3],
                "ci95": [0.0, 0.4], "adjusted_ci97_5": [-0.1, 0.5]} for model in MODELS}}), encoding="utf-8")
            result = v2_data(path, "frozen")
            self.assertEqual(len(result["cells"]), 9900)
            self.assertEqual(len(result["effects"]), 2)
            lines = cells.read_text(encoding="utf-8").splitlines()
            cells.write_text("\n".join(lines[:-2] + lines[-1:]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "policy grid"):
                v2_data(path, "frozen")


if __name__ == "__main__":
    unittest.main()
