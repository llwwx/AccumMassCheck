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

    def test_variable_length_sum_reduction_gradient(self):
        # Variable-length token/sample groups summed per microbatch.
        samples = [1, 2, 3, 4, 5, 6, 7, 8]
        micro = [samples[:5], samples[5:7], samples[7:]]
        total = len(samples)
        true_gradient = sum(-4 * x * x for x in samples) / total
        sum_grads = [sum(-4 * x * x for x in g) for g in micro]

        for scale, expected in [(1.0 / total, True), (1.0 / len(micro), False)]:
            got = sum(scale * g for g in sum_grads)
            report = analyze(
                {
                    "updates": [
                        {
                            "id": "sum-varlen",
                            "microbatches": [
                                {"count": len(g), "reduction": "sum", "scale": scale} for g in micro
                            ],
                        }
                    ]
                },
                Path("."),
            )
            self.assertEqual(report["ok"], expected)
            self.assertEqual(abs(got - true_gradient) < 1e-12, expected)

    def test_early_flush_under_scaling_detected(self):
        # Three equal microbatches accumulated while dividing by K=4 shrinks effective gradient.
        samples = [1, 2, 3, 4, 5, 6]
        micro = [samples[0:2], samples[2:4], samples[4:6]]
        true_gradient = sum(-4 * x * x for x in samples) / len(samples)
        grads = [sum(-4 * x * x for x in g) / len(g) for g in micro]
        got = sum(0.25 * g for g in grads)

        report = analyze(
            {
                "updates": [
                    {
                        "id": "early-flush",
                        "microbatches": [
                            {"count": len(g), "reduction": "mean", "scale": 0.25} for g in micro
                        ],
                    }
                ]
            },
            Path("."),
        )
        self.assertFalse(report["ok"])
        self.assertAlmostEqual(report["details"]["updates"][0]["actual_mass"], 0.75)
        self.assertAlmostEqual(got, 0.75 * true_gradient)
