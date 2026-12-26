"""Unit tests for Task C seed-level paired cluster bootstrap."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from duckagent.paired import paired_bootstrap, paired_bootstrap_from_csv

ARCHIVED_RUA_V02_ROOT = os.environ.get("RUA_V02_ARCHIVE")


class TestPairedBootstrap(unittest.TestCase):
    """Verify paired bootstrap math, strict input checks, and archived RUA v0.2 parity."""

    @unittest.skipUnless(ARCHIVED_RUA_V02_ROOT, "optional archive: set RUA_V02_ARCHIVE")
    def test_reproduces_archived_rua_v02_guard_vs_adaptive_exact(self) -> None:
        csv_path = Path(ARCHIVED_RUA_V02_ROOT) / "episodes.csv"
        paired_json = Path(ARCHIVED_RUA_V02_ROOT) / "paired.json"
        self.assertTrue(
            csv_path.is_file(),
            f"archived RUA v0.2 episodes.csv not accessible at {csv_path}",
        )

        res = paired_bootstrap_from_csv(
            csv_path,
            new_method="guard",
            reference_method="adaptive",
            metric_col="end",
            n_resamples=10000,
            rng_seed=42,
            binary=True,
        )
        self.assertEqual(res["delta_pp"], 4.714)
        self.assertEqual(res["interval"], [1.714, 7.714])

        # Cross-check all three archived pairs against paired.json
        expected = json.loads(paired_json.read_text(encoding="utf-8"))
        for entry in expected:
            got = paired_bootstrap_from_csv(
                csv_path,
                new_method=entry["new"],
                reference_method=entry["reference"],
                metric_col="end",
                n_resamples=10000,
                rng_seed=42,
                binary=True,
            )
            self.assertEqual(got["delta_pp"], entry["delta_pp"])
            self.assertEqual(got["interval"], entry["interval"])

    def test_local_known_effect(self):
        rows=[dict(case="local",seed=seed,method=m,end_success=x)
              for seed in range(4) for m,x in (("guard",1),("adaptive",0))]
        got=paired_bootstrap(rows,new_method="guard",reference_method="adaptive",n_resamples=500)
        self.assertEqual(got["delta_pp"],100.0)

    def test_rejects_duplicate_case_seed_method(self) -> None:
        rows = [
            {"case": "clean", "seed": 0, "method": "window", "end_success": 1},
            {"case": "clean", "seed": 0, "method": "window", "end_success": 0},
            {"case": "clean", "seed": 0, "method": "direct", "end_success": 1},
        ]
        with self.assertRaises(ValueError) as ctx:
            paired_bootstrap(rows, new_method="window", reference_method="direct")
        self.assertIn("duplicate", str(ctx.exception))

    def test_rejects_missing_pairs_and_unbalanced_grid(self) -> None:
        missing_ref = [
            {"case": "clean", "seed": 0, "method": "window", "end_success": 1},
            {"case": "clean", "seed": 0, "method": "direct", "end_success": 1},
            {"case": "clean", "seed": 1, "method": "window", "end_success": 1},
        ]
        with self.assertRaises(ValueError) as ctx:
            paired_bootstrap(missing_ref, new_method="window", reference_method="direct")
        self.assertIn("missing", str(ctx.exception))

        unbalanced_case = [
            {"case": "clean", "seed": 0, "method": "window", "end_success": 1},
            {"case": "clean", "seed": 0, "method": "direct", "end_success": 1},
            {"case": "jitter", "seed": 0, "method": "window", "end_success": 1},
            {"case": "jitter", "seed": 0, "method": "direct", "end_success": 0},
            {"case": "clean", "seed": 1, "method": "window", "end_success": 1},
            {"case": "clean", "seed": 1, "method": "direct", "end_success": 1},
        ]
        with self.assertRaises(ValueError):
            paired_bootstrap(
                unbalanced_case, new_method="window", reference_method="direct"
            )

    def test_rejects_non_binary_metric_and_same_method(self) -> None:
        bad_val = [
            {"case": "clean", "seed": 0, "method": "window", "end_success": 2},
            {"case": "clean", "seed": 0, "method": "direct", "end_success": 1},
        ]
        with self.assertRaises(ValueError) as ctx:
            paired_bootstrap(bad_val, new_method="window", reference_method="direct")
        self.assertIn("non-binary", str(ctx.exception))

        with self.assertRaises(ValueError):
            paired_bootstrap(bad_val, new_method="window", reference_method="window")

    def test_flips_and_determinism(self) -> None:
        rows = [
            {"case": "c1", "seed": 0, "method": "window", "end_success": 1},
            {"case": "c1", "seed": 0, "method": "direct", "end_success": 0},
            {"case": "c2", "seed": 0, "method": "window", "end_success": 0},
            {"case": "c2", "seed": 0, "method": "direct", "end_success": 1},
            {"case": "c1", "seed": 1, "method": "window", "end_success": 1},
            {"case": "c1", "seed": 1, "method": "direct", "end_success": 0},
            {"case": "c2", "seed": 1, "method": "window", "end_success": 1},
            {"case": "c2", "seed": 1, "method": "direct", "end_success": 1},
        ]
        r1 = paired_bootstrap(rows, new_method="window", reference_method="direct")
        r2 = paired_bootstrap(rows, new_method="window", reference_method="direct")
        self.assertEqual(r1, r2)
        self.assertEqual(r1["gains"], 2)
        self.assertEqual(r1["losses"], 1)
        self.assertEqual(r1["ties"], 1)
        self.assertAlmostEqual(r1["delta_pp"], 25.0)
        self.assertEqual(len(r1["flip_episodes"]), 3)


if __name__ == "__main__":
    unittest.main()
