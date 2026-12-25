import unittest

import torch
from src.temporal import temporal_step
from src.residual import correction
from src.symmetry import dot


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.s, self.g, self.k, self.v = torch.eye(4, dtype=torch.float64).split(1)

    def step(self, history, k=None, cap=0.15, decay=0.9, replay=None):
        return temporal_step(
            self.v,
            self.g,
            self.k if k is None else k,
            self.s,
            history,
            cap,
            decay,
            replay,
        )

    def test_past_only(self):
        history = torch.zeros_like(self.k)
        delta, _, alpha = self.step(history)
        self.assertEqual(alpha.item(), 0)
        self.assertEqual(delta.norm(), 0)
        torch.testing.assert_close(history, 0.1 * self.k)
        self.assertAlmostEqual(self.step(history)[2].item(), 0.15)
        torch.testing.assert_close(history, 0.19 * self.k)

    def test_reprojection(self):
        history = self.k + 100 * self.s + 100 * self.g
        delta, _, alpha = self.step(history, self.k - 100 * self.s - 100 * self.g)
        torch.testing.assert_close(delta, -0.15 * (self.v + self.k))
        self.assertAlmostEqual(alpha.item(), 0.15)

    def test_no_agreement(self):
        for prior in [-self.k, self.v, self.s + self.g]:
            self.assertEqual(self.step(prior)[2].item(), 0)
        self.assertEqual(self.step(self.k.clone(), self.g)[2].item(), 0)

    def test_replay(self):
        d, r, _ = self.step(-self.k, replay=torch.tensor([[0.12]], dtype=torch.double))
        u, q = correction(self.v, self.g, self.k, self.s, 0.12, "guide")
        torch.testing.assert_close(d, u)
        torch.testing.assert_close(r, q)

    def test_invariants_over_time(self):
        rng = torch.Generator().manual_seed(402)
        history = torch.zeros(32, 16, dtype=torch.double)
        for i in range(64):
            v, g, k, s = torch.randn(4, 32, 16, dtype=torch.double, generator=rng)
            cap = 1 - i / 63
            d, r, a = temporal_step(v, g, k, s, history, cap, 0.9)
            self.assertTrue(((a >= 0) & (a <= cap)).all())
            for x in (s, g):
                self.assertLess(dot(d, x).abs().max(), 1e-12)
            self.assertLess(dot(d, k).max(), 1e-12)
            self.assertLess((dot(r + d, r + d) - dot(r, r)).max(), 1e-12)

    def test_boundaries(self):
        for cap, decay in [(1.1, 0.9), (-0.1, 0.9), (0.1, 1), (0.1, -1)]:
            with self.assertRaises(ValueError):
                self.step(self.k.clone(), cap=cap, decay=decay)
