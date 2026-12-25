import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from accummasscheck import __version__, analyze, main

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT / "examples"
GOOD = json.loads((ROOT / "clean.json").read_text(encoding="utf-8"))
BAD = json.loads((ROOT / "flagged.json").read_text(encoding="utf-8"))


class AcceptanceTest(unittest.TestCase):
    def test_positive(self):
        self.assertTrue(analyze(GOOD, ROOT)["ok"])

    def test_negative(self):
        self.assertFalse(analyze(BAD, ROOT)["ok"])

    def test_deterministic(self):
        self.assertEqual(analyze(GOOD, ROOT), analyze(GOOD, ROOT))

    def test_golden_fixture_reports_match(self):
        for name, expected_ok in [("clean", True), ("flagged", False)]:
            with self.subTest(name=name):
                payload = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
                expected = json.loads((ROOT / f"{name}.report.json").read_text(encoding="utf-8"))
                got = analyze(payload, ROOT)
                self.assertEqual(got, expected)
                self.assertEqual(got["ok"], expected_ok)

    def test_cli_positive_negative(self):
        for name, code in [("clean", 0), ("flagged", 1)]:
            with self.subTest(name=name):
                p = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "accummasscheck",
                        str(ROOT / (name + ".json")),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(p.returncode, code, p.stderr)
                self.assertEqual(json.loads(p.stdout), analyze(GOOD if code == 0 else BAD, ROOT))

    def test_cli_human_readable_output_and_direct_script(self):
        for name, code, status in [("clean", 0, "PASS"), ("flagged", 1, "REVIEW")]:
            with self.subTest(name=name):
                p = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "accummasscheck.py"),
                        str(ROOT / f"{name}.json"),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                self.assertEqual(p.returncode, code, p.stderr)
                self.assertIn(f"AccumMassCheck  |  {status}", p.stdout)
                self.assertIn("bad_microbatches", p.stdout)
                self.assertIn("use --json for diagnostic details", p.stdout)

    def test_cli_version(self):
        p = subprocess.run(
            [sys.executable, "-m", "accummasscheck", "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), __version__)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text('{"x":1,"x":2}', encoding="utf-8")
            r = subprocess.run(
                [sys.executable, "-m", "accummasscheck", str(p), "--json"],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(r.returncode, 2)
            self.assertIn("duplicate JSON key", r.stderr)

    def test_cli_input_errors_return_exit_2(self):
        cases = [
            (
                "nan_const",
                '{"updates":[{"id":"u","microbatches":[{"count":1,"reduction":"mean","scale":NaN}]}]}',
                "invalid JSON constant",
            ),
            (
                "inf_const",
                '{"updates":[{"id":"u","microbatches":[{"count":1,"reduction":"mean","scale":Infinity}]}]}',
                "invalid JSON constant",
            ),
            ("non_object_root", "[]", "input must be JSON object"),
            ("malformed_json", "{not valid json", "input error:"),
            ("missing_key", '{"updates":[{"id":"u"}]}', "input error:"),
        ]
        with tempfile.TemporaryDirectory() as d:
            for label, content, expected_err in cases:
                with self.subTest(case=label):
                    path = Path(d) / f"{label}.json"
                    path.write_text(content, encoding="utf-8")
                    out = io.StringIO()
                    err = io.StringIO()
                    with redirect_stdout(out), redirect_stderr(err):
                        rc = main([str(path), "--json"])
                    self.assertEqual(rc, 2)
                    self.assertEqual(out.getvalue(), "")
                    self.assertIn(expected_err, err.getvalue())

            missing = Path(d) / "does-not-exist.json"
            err = io.StringIO()
            with redirect_stderr(err):
                rc = main([str(missing)])
            self.assertEqual(rc, 2)
            self.assertIn("input error:", err.getvalue())

    def test_equal_mass_is_not_equal_weight(self):
        r = analyze(BAD, ROOT)["details"]["updates"][0]
        self.assertEqual(r["actual_mass"], 1)
        self.assertEqual(r["microbatches"][1]["unit_gain"], 2)

    def test_sum(self):
        x = {
            "updates": [
                {"id": "u", "microbatches": [{"count": 5, "reduction": "sum", "scale": 0.2}]}
            ]
        }
        report = analyze(x, ROOT)
        self.assertTrue(report["ok"])
        mb = report["details"]["updates"][0]["microbatches"][0]
        self.assertAlmostEqual(mb["ideal_scale"], 0.2)
        self.assertAlmostEqual(mb["unit_gain"], 1.0)

    def test_mixed_mean_and_sum_microbatches(self):
        payload = {
            "updates": [
                {
                    "id": "mixed",
                    "microbatches": [
                        {"count": 6, "reduction": "mean", "scale": 0.6},
                        {"count": 4, "reduction": "sum", "scale": 0.1},
                    ],
                }
            ]
        }
        report = analyze(payload, ROOT)
        self.assertTrue(report["ok"])
        update = report["details"]["updates"][0]
        self.assertEqual(update["units"], 10)
        self.assertAlmostEqual(update["actual_mass"], 1.0)
        self.assertEqual(update["bad_microbatches"], 0)

    def test_multi_update_aggregation_and_zero_scale(self):
        payload = {
            "updates": [
                {
                    "id": "step-0",
                    "microbatches": [
                        {"count": 2, "reduction": "mean", "scale": 0.5},
                        {"count": 2, "reduction": "mean", "scale": 0.5},
                    ],
                },
                {
                    "id": "step-1",
                    "microbatches": [
                        {"count": 2, "reduction": "mean", "scale": 0.5},
                        {"count": 2, "reduction": "mean", "scale": 0.0},
                    ],
                },
            ]
        }
        report = analyze(payload, ROOT)
        self.assertFalse(report["ok"])
        self.assertEqual(report["summary"], {"updates": 2, "bad_microbatches": 1})
        u0, u1 = report["details"]["updates"]
        self.assertEqual(u0["bad_microbatches"], 0)
        self.assertEqual(u1["bad_microbatches"], 1)
        self.assertAlmostEqual(u1["actual_mass"], 0.5)
        self.assertEqual(u1["microbatches"][1]["unit_gain"], 0.0)
        self.assertFalse(u1["microbatches"][1]["pass"])

    def test_tolerance_boundary_and_large_count(self):
        payload = {
            "tolerance": 0.01,
            "updates": [
                {
                    "id": "near-exact",
                    "microbatches": [
                        {"count": 10**12, "reduction": "mean", "scale": 1.005},
                    ],
                }
            ],
        }
        self.assertTrue(analyze(payload, ROOT)["ok"])
        payload["tolerance"] = 0.001
        self.assertFalse(analyze(payload, ROOT)["ok"])
        payload["tolerance"] = 0
        payload["updates"][0]["microbatches"][0]["scale"] = 1.0
        self.assertTrue(analyze(payload, ROOT)["ok"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            analyze({"updates": [{"id": "a", "microbatches": []}]}, ROOT)

    def test_validation_rejects_bad_inputs(self):
        invalid_payloads = [
            ("empty_updates", {"updates": []}),
            ("updates_not_list", {"updates": {}}),
            ("update_not_dict", {"updates": ["bad"]}),
            (
                "empty_id",
                {
                    "updates": [
                        {"id": "", "microbatches": [{"count": 1, "reduction": "mean", "scale": 1}]}
                    ]
                },
            ),
            (
                "non_string_id",
                {
                    "updates": [
                        {"id": 1, "microbatches": [{"count": 1, "reduction": "mean", "scale": 1}]}
                    ]
                },
            ),
            (
                "duplicate_id",
                {
                    "updates": [
                        {
                            "id": "dup",
                            "microbatches": [{"count": 1, "reduction": "mean", "scale": 1}],
                        },
                        {
                            "id": "dup",
                            "microbatches": [{"count": 1, "reduction": "mean", "scale": 1}],
                        },
                    ]
                },
            ),
            ("negative_tolerance", {"tolerance": -1e-6, "updates": GOOD["updates"]}),
            ("bool_tolerance", {"tolerance": True, "updates": GOOD["updates"]}),
            ("nan_tolerance", {"tolerance": math.nan, "updates": GOOD["updates"]}),
            (
                "zero_count",
                {
                    "updates": [
                        {"id": "a", "microbatches": [{"count": 0, "reduction": "mean", "scale": 1}]}
                    ]
                },
            ),
            (
                "bool_count",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [{"count": True, "reduction": "mean", "scale": 1}],
                        }
                    ]
                },
            ),
            (
                "float_count",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [{"count": 2.0, "reduction": "mean", "scale": 1}],
                        }
                    ]
                },
            ),
            (
                "huge_count",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [
                                {"count": 10**12 + 1, "reduction": "mean", "scale": 1}
                            ],
                        }
                    ]
                },
            ),
            (
                "negative_scale",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [{"count": 2, "reduction": "mean", "scale": -0.1}],
                        }
                    ]
                },
            ),
            (
                "bool_scale",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [{"count": 2, "reduction": "mean", "scale": True}],
                        }
                    ]
                },
            ),
            (
                "inf_scale",
                {
                    "updates": [
                        {
                            "id": "a",
                            "microbatches": [{"count": 2, "reduction": "mean", "scale": math.inf}],
                        }
                    ]
                },
            ),
            (
                "bad_reduction",
                {
                    "updates": [
                        {"id": "a", "microbatches": [{"count": 2, "reduction": "none", "scale": 1}]}
                    ]
                },
            ),
            ("mb_not_dict", {"updates": [{"id": "a", "microbatches": [123]}]}),
        ]
        for label, payload in invalid_payloads:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    analyze(payload, ROOT)
