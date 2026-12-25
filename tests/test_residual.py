import unittest
import sys
from pathlib import Path
import torch
from src.residual import Interface, correction

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/optimizers/residual")
)
from benchmark_residual import batches, auxiliary


class ResidualChecks(unittest.TestCase):
    def test_projection(self):
        torch.manual_seed(99)
        for device, tol in [("cpu", 1e-10)] + (
            [("cuda", 2e-5)] if torch.cuda.is_available() else []
        ):
            v, g, k, s = torch.randn(
                4,
                128,
                40,
                dtype=torch.float64 if device == "cpu" else torch.float32,
                device=device,
            )
            s[0] = 0
            g[1] = 0
            k[2] = g[2]
            for a in (0.0, 0.15, 1.0):
                delta, r = correction(v, g, k, s, a, "guide")
                mirror, _ = correction(v, g, k, s, a, "mirror")
                shrink, _ = correction(v, g, k, s, a, "shrink")
                self.assertLessEqual(float((delta * k).sum(1).max()), tol)
                for d in (delta, mirror, shrink):
                    for u in (g, s):
                        self.assertLess(float((d * u).sum(1).abs().max()), tol)
                    torch.testing.assert_close(
                        (r + d).norm(dim=1), (r + delta).norm(dim=1), atol=tol, rtol=tol
                    )
                torch.testing.assert_close(
                    delta.norm(dim=1), mirror.norm(dim=1), atol=tol, rtol=tol
                )
                self.assertTrue(((v + delta).norm(dim=1) <= v.norm(dim=1) + tol).all())
                self.assertEqual(float(delta[2].norm()), 0.0)

    def test_zero(self):
        v = torch.ones(2, 4)
        z = torch.zeros_like(v)
        self.assertTrue(torch.equal(correction(v, z, z, z, 1.0, "guide")[0], z))

    @unittest.skipUnless(torch.cuda.is_available(), "Requires the CUDA training loop")
    def test_disjoint_batches(self):
        for count in (45000, 54000):
            visited = []
            for a, b in batches(
                (None, range(count)), torch.Generator(device="cuda").manual_seed(12100)
            ):
                self.assertFalse(torch.isin(a, b).any())
                visited.append(a)
            self.assertEqual(torch.unique(torch.cat(visited)).numel(), count)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires BF16 autocast")
    def test_auxiliary_isolation(self):
        net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(4), torch.nn.ReLU(), torch.nn.Linear(4, 2)
        ).cuda()
        x = torch.randn(32, 4, device="cuda")
        y = torch.arange(32, device="cuda") % 2
        block = Interface(net[0], net[2])
        before = block.pack().detach().clone()
        state = {name: x.clone() for name, x in net.named_buffers()}
        other = auxiliary(net, x, y, [net[0]])
        self.assertTrue(net[0].track_running_stats)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertTrue(all(torch.isfinite(x).all() for x in other))
        torch.testing.assert_close(dict(net.named_buffers()), state)
        torch.testing.assert_close(block.pack(), before)
        delta = torch.randn_like(before) * 0.01
        block.put(before + delta)
        torch.testing.assert_close(block.pack(), before + delta)
