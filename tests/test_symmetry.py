import copy
import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/optimizers/symmetry")
)
from benchmark import model_for
from src.symmetry import split, steer, SymmetryAdamW


class TestSymmetry(unittest.TestCase):
    def test_geometry(self):
        torch.manual_seed(12)
        for device, tol in [("cpu", 1e-11)] + (
            [("cuda", 2e-5)] if torch.cuda.is_available() else []
        ):
            for d in (7, 12):
                v, s, g = torch.randn(
                    3,
                    32,
                    d,
                    device=device,
                    dtype=torch.float64 if device == "cpu" else torch.float32,
                )
                s[0] = 0
                g[1] = 0
                a, b, r = split(v, s, g)

                def check(x, y):
                    torch.testing.assert_close(x, y, atol=tol, rtol=tol)

                check(a + b + r, v)
                for x, y in [(a, b), (b, r), (r, a)]:
                    check((x * y).sum(1), v.new_zeros(32))
                out, _ = steer(v, s, g, 0.1)
                check(out.norm(dim=1), (v - a).norm(dim=1))
                check((out * g).sum(1), ((v - a) * g).sum(1))
                check((out * s).sum(1), v.new_zeros(32))
                check(steer(v, s, g, 0.0, False)[0], v)

    def test_network_gauges(self):
        torch.manual_seed(51)
        for task, c, d in [("fashion", 1, 28), ("cifar10", 3, 32)]:
            model, a, b = model_for(task)
            model.double().eval()
            x = torch.randn(3, c, d, d, dtype=torch.double)
            y = model(x)
            scale = torch.linspace(0.3, 2, len(a.bias), dtype=torch.double)
            with torch.no_grad():
                a.weight.mul_(scale.reshape(-1, *([1] * (a.weight.ndim - 1))))
                a.bias.mul_(scale)
                b.weight.div_(scale.reshape(1, -1, *([1] * (b.weight.ndim - 2))))
            torch.testing.assert_close(y, model(x), atol=1e-12, rtol=1e-12)

    def test_restart(self):
        torch.manual_seed(19)
        model, a, b = model_for("fashion")
        opt = SymmetryAdamW(
            model.parameters(),
            incoming=a,
            outgoing=b,
            angle=0.1,
            remove=True,
            total_steps=5,
        )

        def step():
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            opt.step()

        step()
        state = copy.deepcopy((model.state_dict(), opt.state_dict()))
        step()
        expected = copy.deepcopy(model.state_dict())
        model.load_state_dict(state[0])
        opt.load_state_dict(state[1])
        step()
        torch.testing.assert_close(expected, model.state_dict())
