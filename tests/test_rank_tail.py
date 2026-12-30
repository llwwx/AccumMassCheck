"""Regressions for rank tail."""

import json
import unittest
from pathlib import Path

from accummasscheck import analyze

ROOT = Path(__file__).resolve().parents[1] / "examples"


def example(name="rank_tail"):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


class RankTailTests(unittest.TestCase):
    def test_published_report_and_input_stability(self):
        data = example()
        self.assertEqual(analyze(data, ROOT), example("rank_tail.report"))
        self.assertEqual(data, example())

    def test_local_mean_bias_and_correct_pre_average_scales(self):
        data = example()
        step = analyze(data, ROOT)["details"]["updates"][0]
        self.assertEqual(step["worker_units"], [3, 1])
        self.assertEqual(step["actual_mass"], 1)
        self.assertEqual(step["microbatches"][1]["unit_gain"], 2)
        batches = data["updates"][0]["microbatches"]
        for b, d in zip(batches, step["microbatches"], strict=True):
            b["scale"] = d["ideal_scale"]
        self.assertEqual([b["scale"] for b in batches], [1.5, 0.5])
        self.assertTrue(analyze(data, ROOT)["ok"])
        self.assertEqual((2 * 1.5 + 10 * 0.5) / 2, (3 * 2 + 10) / 4)

    def test_mixed_reductions_multiple_batches_per_worker(self):
        data = example()
        a, b = data["updates"][0]["microbatches"]
        a.update(reduction="sum", scale=0.4)
        b["scale"] = 0.4
        data["updates"][0]["microbatches"].append(dict(b))
        step = analyze(data, ROOT)
        self.assertTrue(step["ok"])
        self.assertEqual(step["details"]["updates"][0]["worker_units"], [3, 2])

    def test_incomplete_or_invalid_workers(self):
        data = example()
        step = data["updates"][0]
        for size in (0, True, 3, 2.0):
            with self.subTest(size=size), self.assertRaises(ValueError):
                analyze({"updates": [dict(step, worker_count=size)]}, ROOT)
        for bad in (0, True, -1, 2, None):
            step["microbatches"][1]["worker"] = bad
            with self.assertRaises(ValueError):
                analyze(data, ROOT)
        del step["worker_count"]
        with self.assertRaises(ValueError):
            analyze(data, ROOT)

    def test_reject_non_finite_gain(self):
        data = example()
        data["updates"][0]["microbatches"][1]["scale"] = 1.7e308
        with self.assertRaises(ValueError):
            analyze(data, ROOT)
