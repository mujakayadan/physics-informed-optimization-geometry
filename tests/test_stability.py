import unittest
import torch

from src.stability import turns, select
from src.symmetry import dot


class StabilityChecks(unittest.TestCase):
    def test_rotation(self):
        gen = torch.Generator().manual_seed(405)
        for dims in (7, 16, 77):
            v, g, k, s = torch.randn(4, 100, dims, generator=gen, dtype=torch.float64)
            plus, minus, lapse = turns(v, g, k, s, 0.15)
            self.assertTrue(((lapse >= 0) & (lapse <= 1)).all())
            self.assertGreater((plus - minus).norm(), 0)
            for d in (plus, minus):
                self.assertLess(dot(g, d).abs().max(), 1e-11)
                self.assertLess(dot(s, d).abs().max(), 1e-11)
                torch.testing.assert_close(
                    dot(v + d, v + d), dot(v, v), atol=1e-11, rtol=0
                )

    def test_degenerate(self):
        v, g, k, s = torch.eye(4).split(1)
        for main, cap in ((g, 0), (0 * g, 0.15), (v, 0.15)):
            plus, minus, _ = turns(v, main, k, s, cap)
            self.assertEqual(plus.norm() + minus.norm(), 0)

    def test_lapse(self):
        v, k, g, s = torch.eye(4).split(1)
        a, b, lapse = turns(v, g, k, s, 0.15)
        self.assertAlmostEqual(lapse.item(), 2 ** (-0.5))
        self.assertLess(turns(v, g, k * 100, s, 0.15)[0].norm(), a.norm())
        self.assertAlmostEqual(a.norm().item(), b.norm().item())

    def test_selection(self):
        self.assertEqual(select((1, 1), (2, 2)), 1)
        self.assertEqual(select((3, 2), (-1, 1)), 2)
        self.assertEqual(select((1, 0), (0, 1)), 0)
        self.assertEqual(select((-1, -2)), 0)
        with self.assertRaises(ValueError):
            select((float("nan"), 1))

    def test_oracle_regret(self):
        rng = torch.Generator().manual_seed(89)
        for _ in range(100):
            p, q = torch.randn(2, 2, 2, generator=rng, dtype=torch.double)
            choice = select(*p.tolist())
            gains = [0.0, *q.amin(0).tolist()]
            self.assertLessEqual(
                max(gains) - gains[choice], 2 * (p - q).abs().max().item() + 1e-12
            )
