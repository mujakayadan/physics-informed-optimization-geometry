import unittest
from copy import deepcopy

import torch
from torch import nn

from src.continuation import advance, accept, forecast, score
from src.residual import Interface


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(307)
        self.model = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 2))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.block = Interface(self.model[0], self.model[2])
        self.batches = [
            (torch.randn(8, 3), torch.randint(0, 2, (8,))) for _ in range(5)
        ]
        advance(self.model, self.opt, self.batches[0])
        self.base = self.block.pack().detach()
        self.candidate = self.base + 0.1

    def predict(self, horizon=3):
        return forecast(
            self.model,
            self.opt,
            self.block,
            self.candidate,
            self.batches[1:4],
            self.batches[-1],
            horizon,
        )

    def test_threshold(self):
        self.assertTrue(accept(0.1))
        self.assertFalse(accept(0))
        self.assertFalse(accept(-1))
        for invalid in (float("nan"), float("inf")):
            with self.assertRaises(ArithmeticError):
                accept(invalid)

    def test_branch_isolation(self):
        before = deepcopy(self.opt.state_dict())
        _, branches = self.predict()
        torch.testing.assert_close(self.opt.state_dict(), before)
        torch.testing.assert_close(self.block.pack(), self.base)
        self.assertTrue(self.model.training)
        for net, opt in branches:
            for p, q in zip(
                net.parameters(), opt.param_groups[0]["params"], strict=True
            ):
                self.assertIs(p, q)
                self.assertEqual(opt.state[p]["step"], 4)

    def test_gain_against_manual_rollout(self):
        gains, _ = self.predict()
        judge = self.batches[-1]
        base = deepcopy((self.model, self.opt))
        self.block.put(self.candidate)
        for i in range(4):
            if i in (0, 3):
                self.assertAlmostEqual(
                    gains[i], score(base[0], judge) - score(self.model, judge)
                )
            if i < 3:
                advance(*base, self.batches[i + 1])
                advance(self.model, self.opt, self.batches[i + 1])

    def test_zero_turn(self):
        self.candidate = self.base
        gains, _ = self.predict()
        self.assertEqual(gains, {0: 0.0, 3: 0.0})

    def test_immediate_and_horizon(self):
        self.assertEqual(self.predict(0)[0][0], self.predict()[0][0])
        for h in (-1, 4):
            with self.assertRaises(ValueError):
                self.predict(h)

    def test_judge_split(self):
        for n in [45000, 54000]:
            for j in range(4, (n + 511) // 512 - 12, 16):

                def rows(offset, size):
                    return {(512 * j + offset + t) % n for t in range(size)}

                a, b, c = rows(0, 13 * 512), rows(n // 2, 128), rows(n // 3, 512)
                self.assertFalse((a & b) | (a & c) | (b & c))
