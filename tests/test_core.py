import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from accummasscheck import analyze

ROOT = Path(__file__).resolve().parents[1] / "examples"
GOOD = json.loads((ROOT / "clean.json").read_text(encoding="utf-8"))
BAD = json.loads((ROOT / "flagged.json").read_text(encoding="utf-8"))


class AcceptanceTest(unittest.TestCase):
    def test_positive(self):
        self.assertTrue(analyze(GOOD, ROOT)["ok"])

    def test_negative(self):
        self.assertFalse(analyze(BAD, ROOT)["ok"])

    def test_deterministic(self):
        self.assertEqual(analyze(GOOD, ROOT), analyze(GOOD, ROOT))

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
                )
                self.assertEqual(p.returncode, code, p.stderr)
                self.assertEqual(json.loads(p.stdout), analyze(GOOD if code == 0 else BAD, ROOT))

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text('{"x":1,"x":2}', encoding="utf-8")
            r = subprocess.run(
                [sys.executable, "-m", "accummasscheck", str(p), "--json"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 2)
            self.assertIn("duplicate JSON key", r.stderr)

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
        self.assertTrue(analyze(x, ROOT)["ok"])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            analyze({"updates": [{"id": "a", "microbatches": []}]}, ROOT)
