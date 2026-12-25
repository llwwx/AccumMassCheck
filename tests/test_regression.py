import unittest
from pathlib import Path

from accummasscheck import analyze


class RegressionStep(unittest.TestCase):
    def test_actual_scalar_gradient(self):
        # y=2x, w=0, MSE: gradient dL/dw=-4*x^2.
        samples = [1, 2, 3, 5]
        micro = [samples[:3], samples[3:]]
        true_gradient = sum(-4 * x * x for x in samples) / len(samples)
        grads = [sum(-4 * x * x for x in g) / len(g) for g in micro]
        for weights, expected in [([0.75, 0.25], True), ([0.5, 0.5], False)]:
            got = sum(a * b for a, b in zip(weights, grads, strict=True))
            report = analyze(
                {
                    "updates": [
                        {
                            "id": "actual",
                            "microbatches": [
                                {"count": len(g), "reduction": "mean", "scale": s}
                                for g, s in zip(micro, weights, strict=True)
                            ],
                        }
                    ]
                },
                Path("."),
            )
            self.assertEqual(report["ok"], expected)
            self.assertEqual(abs(got - true_gradient) < 1e-12, expected)
