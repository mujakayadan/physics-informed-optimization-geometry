"""Run with python -m unittest discover -s tests -p test_orbital.py."""

from __future__ import annotations

import copy
import math
import unittest

import torch

from src.orbital import (
    AngularMomentumSGD,
    OrbitalAdamW,
    OrbitalCayley,
    OrbitalSGD,
    SymplecticOrbital,
    angular_momentum,
    decompose,
    orbital_cayley,
    schedule_factor,
)

F64 = torch.float64
close = torch.testing.assert_close


def wedge(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Tiny test oracle only. No optimizer forms the matrix."""
    return torch.outer(x, v) - torch.outer(v, x)


class Geometry(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(73)

    def vector(self):
        return torch.randn(13, generator=self.generator, dtype=F64)

    def test_gram_identity_and_orthogonality(self):
        r, v = self.vector(), self.vector()
        for dtype in [F64, torch.float32, torch.bfloat16, torch.float16]:
            with self.subTest(dtype=dtype):
                x, u = r.to(dtype), v.to(dtype)
                a, b = decompose(x, u)
                x, u = x.to(a), u.to(a)
                close(a + b, u)
                close(x @ b, x.new_zeros(()))
                close(a @ b, x.new_zeros(()))
                gram = (x @ x) * (u @ u) - (x @ u).square()
                close(angular_momentum(x, u).square(), gram)
                close(gram, 0.5 * wedge(x, u).square().sum())
                close(wedge(x, u).T, -wedge(x, u))

    def test_degenerate_cases(self):
        x = self.vector()
        for r, v in [(x, x), (x, -x), (0*x, x), (x, 0*x), (1e-20*x, x), (x[0], x[1])]:
            close(angular_momentum(r, v), v.new_zeros(()))
            close(orbital_cayley(r, v, 0.2), v)
            close(sum(decompose(r, v)), v)

    def test_norm_and_orientation(self):
        r, v = self.vector(), self.vector()
        close(orbital_cayley(r, v, -0.35).norm(), v.norm(), atol=2e-14, rtol=0)
        e1, e2 = torch.eye(2, dtype=F64)
        out = orbital_cayley(e1, e2, 1)
        close(out, -e1)
        self.assertAlmostEqual(float(angular_momentum(e1, out)), 0)
        self.assertAlmostEqual(float(angular_momentum(e1, e2)), 1)

    def test_nearly_collinear_cayley_norm(self):
        for dtype in (torch.float32, F64):
            generator = torch.Generator().manual_seed(3291)
            for power in (-3, -5, -6, -7, -9, -11, -12, -13):
                for _ in range(100):
                    r = torch.randn(32, dtype=dtype, generator=generator)
                    v = r + 10**power * torch.randn(32, dtype=dtype, generator=generator)
                    rotated = orbital_cayley(r, v, 0.2)
                    close(rotated.norm(), v.norm(), atol=0, rtol=8 * torch.finfo(dtype).eps)

    def test_heavy_ball_torque_and_transport(self):
        x, center, v, grad, delta = [self.vector() for _ in range(5)]
        r = x - center
        p = x.clone()
        p.grad = grad
        opt = OrbitalSGD([p], momentum=0.7, lr=0.15, strength=0)
        opt.state[p]["velocity"] = v.clone()
        opt.step()
        u = opt.state[p]["velocity"]
        close(p, x + u)
        m = 0.7 * wedge(r, v) - 0.15 * wedge(r, grad)
        close(wedge(p - center, u), m)
        close(wedge(p - center - delta, u), m - wedge(delta, u))
        close(wedge(p - center - delta, u - delta), m - wedge(r, delta))

    def test_centered_rotation_covariance(self):
        r, v = self.vector(), self.vector()
        q = torch.linalg.qr(torch.randn(13, 13, generator=self.generator, dtype=F64)).Q
        close(orbital_cayley(q @ r, q @ v, 0.37), q @ orbital_cayley(r, v, 0.37))
        close(angular_momentum(q @ r, q @ v), angular_momentum(r, v))

    def test_schedule_endpoints(self):
        for schedule in ("cosine", "linear", "exponential"):
            values = [schedule_factor(schedule, i, 10) for i in range(12)]
            self.assertEqual(values[0], 1)
            self.assertEqual(values[9:], [0, 0, 0])
            self.assertEqual(values, sorted(values, reverse=True))


class Optimizers(unittest.TestCase):
    def test_zero_and_tracking_adamw_with_scheduler_and_groups(self):
        for dtype in (torch.float32, F64):
            p, q = torch.arange(12, dtype=dtype).reshape(3, 4), torch.tensor(0.4, dtype=dtype)
            ref = [p.clone(), q.clone()]
            trial = [p.clone(), q.clone()]

            def groups(xs):
                return [{"params": [xs[0]], "lr": 0.001, "strength": 0.0},
                        {"params": [xs[1]], "mode": "track", "weight_decay": 0.09}]

            kwargs = dict(lr=0.01, weight_decay=0.15, betas=(0.86, 0.982), eps=1e-7)
            opts = (OrbitalAdamW(groups(trial), **kwargs), torch.optim.AdamW(groups(ref), **kwargs))
            schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=17) for o in opts]
            for t in range(17):
                for a, b in zip(ref, trial, strict=True):
                    a.grad = b.grad = None if t % 4 == 2 and a.ndim else (a * (t + 1)).cos()
                for opt, scheduler in zip(opts, schedulers, strict=True):
                    opt.step()
                    scheduler.step()
                close(trial, ref, atol=0, rtol=0)

    def test_gain_bound_bootstrap_and_fixed_target(self):
        p = torch.tensor([1., 0.], dtype=F64)
        opt = AngularMomentumSGD([p], lr=1, momentum=0, target="fixed",
                                 center="origin", max_gain=2, strength=1)
        p.grad = torch.tensor([0., -1.], dtype=F64)
        opt.step()
        close(p, p.new_tensor([1., 1.]))
        close(opt.state[p]["budget"], p.new_tensor(1.0))
        p.grad = torch.tensor([0.1, -0.1], dtype=F64)
        opt.step()
        close(p, p.new_tensor([0.8, 1.2]))
        p.grad = torch.tensor([1.2, -0.8], dtype=F64)
        before = p.clone()
        opt.step()
        close(angular_momentum(before, p - before), p.new_tensor(1.0))
        p.grad.zero_()
        before = p.clone()
        opt.step()
        close(p, before, rtol=0, atol=0)

    def test_cayley_and_scale(self):
        for cls, opts, expected in [
            (OrbitalCayley, {}, [0., 0.]),
            (OrbitalSGD, {"radial_gain": 2., "tangential_gain": 0.5}, [1., 0.5]),
            (OrbitalSGD, {"mode": "radial"}, [1., 0.]),
            (OrbitalSGD, {"mode": "tangential"}, [1., 1.]),
        ]:
            p = torch.tensor([1., 0.], dtype=F64)
            p.grad = p.new_tensor([0., -1.])
            cls([p], lr=1, momentum=0, center="origin", strength=1, **opts).step()
            close(p, p.new_tensor(expected))

    def test_all_modes_and_centers(self):
        for center in ("origin", "initial", "ema", "polyak", "best", "quadratic", "diagonal", "oracle"):
            for mode in ("angular", "scale", "cayley", "random", "radial", "tangential",
                         "matched", "equal_norm", "track"):
                p = torch.tensor([0.3, -0.8], dtype=F64)
                opt = OrbitalAdamW([p], center=center, oracle_center=torch.zeros_like(p),
                                   mode=mode, check_finite=True, target="adaptive")
                for step in range(5):
                    p.grad = p.new_tensor([0.5 * step, 1 - 0.5 * step])
                    opt.step(loss=p.new_tensor(5 - step))
                self.assertTrue(torch.isfinite(p).all())
                if center == "best":
                    self.assertEqual(opt.state[p]["best_loss"], 1)

    def test_group_matches_one_vector(self):
        for cls in (OrbitalAdamW, OrbitalSGD, OrbitalCayley, AngularMomentumSGD):
            x = torch.arange(-2., 4., dtype=F64)
            xs = [x[:2].clone(), x[2:5].clone(), x[5].clone()]
            single = cls([x], strength=0.4, center="initial")
            grouped = cls(xs, strength=0.4, center="initial", grouping="group")
            for i in range(7):
                x.grad = (x * (i + 0.1)).cos()
                xs[0].grad, xs[1].grad, xs[2].grad = x.grad[:2], x.grad[2:5], x.grad[5]
                single.step()
                grouped.step()
                close(x, torch.cat([z.reshape(-1) for z in xs]), atol=2e-12, rtol=2e-12)

    def test_checkpoint_precision(self):
        for dtype in (F64, torch.float32, torch.float16, torch.bfloat16):
            for placement, units, schedule in [
                ("pre", "normalized", "gradient"), ("post", "displacement", "cosine"),
                ("metric", "normalized", "curvature"),
            ]:
                x = torch.tensor([1., -1., 0.7], dtype=dtype)
                opt = OrbitalAdamW([x], lr=0.03, placement=placement, units=units,
                                   schedule=schedule, total_steps=11)
                for i in range(4):
                    x.grad = (x + i).cos()
                    opt.step()
                y = x.clone()
                restored = OrbitalAdamW([y])
                restored.load_state_dict(copy.deepcopy(opt.state_dict()))
                for i in range(4, 11):
                    x.grad = y.grad = (x + i).cos()
                    opt.step()
                    restored.step()
                    close(x, y, rtol=0, atol=0)
                    close(opt.state[x], restored.state[y], rtol=0, atol=0)
                    self.assertTrue(torch.isfinite(x).all())
                if dtype in (torch.float16, torch.bfloat16):
                    for t in restored.state[y].values():
                        if isinstance(t, torch.Tensor):
                            self.assertEqual(t.dtype, torch.float32)

    def test_angular_translation_and_ema(self):
        x = torch.tensor([1., -2., 0.5], dtype=F64)
        shift = torch.tensor([3., 1., -0.5], dtype=F64)
        y = x + shift
        opts = [AngularMomentumSGD([p], ema=0.75, lr=0.01, strength=0.7) for p in (x, y)]
        center = x.clone()
        for i in range(10):
            x.grad = y.grad = torch.cos(x * (i + 1))
            for opt in opts:
                opt.step()
            center = center.lerp(x, 0.25)
            close(opts[0].state[x]["center"], center)
            close(y, x + shift, atol=2e-13, rtol=2e-13)

    def test_no_random_state_leak(self):
        p = torch.tensor([1., 1.], dtype=F64)
        p.grad = p.clone()
        opt = OrbitalAdamW([p], mode="random")
        before = torch.get_rng_state()
        opt.step()
        close(torch.get_rng_state(), before)

    def test_failure_diagnostics(self):
        p = torch.tensor([0., 1.])
        for bad in (dict(strength=-1), dict(max_gain=0.75), dict(lr=math.nan),
                    dict(schedule="cosine"), dict(center="unknown"), dict(ema=1.0)):
            with self.assertRaises(ValueError):
                OrbitalAdamW([p], **bad)
        opt = OrbitalAdamW([p], check_finite=True)
        p.grad = p.new_tensor([0., math.nan])
        with self.assertRaises(FloatingPointError):
            opt.step()
        self.assertFalse(opt.state)
        with self.assertRaises(ValueError):
            OrbitalSGD([p], center="best").step()

    def test_verlet_angular_contraction(self):
        for beta in (1., 0.98):
            x = torch.tensor([1., 0., 0.2], dtype=F64, requires_grad=True)
            c = torch.tensor([0., 0.4, 0.2], dtype=F64)
            v = torch.tensor([0., 1., 0.3], dtype=F64)
            opt = SymplecticOrbital([x], lr=0.05, momentum=beta)
            opt.state[x]["velocity"] = v
            m0 = wedge(x.detach() - c, v)
            evaluations = 0

            def closure():
                nonlocal evaluations
                evaluations += 1
                opt.zero_grad()
                value = 0.5 * (x - c).square().sum()
                value.backward()
                return value

            for step in range(150):
                opt.step(closure)
                close(wedge(x.detach() - c, v), m0 * beta**(step + 1), atol=2e-14, rtol=2e-14)
            self.assertEqual(evaluations, 300)


    def test_placement_against_manual_direction(self):
        for placement in ("post", "pre", "metric"):
            p = torch.tensor([1.2, 0.5, -0.4], dtype=F64)
            p.grad = p.new_tensor([-1., 2., 0.3])
            d = p.grad.abs() + 1e-8
            if placement == "pre":
                r, u, divisor = p, -p.grad, d
            elif placement == "metric":
                r, u, divisor = p * d.sqrt(), -p.grad / d.sqrt(), d.sqrt()
            else:
                r, u, divisor = p, -p.grad / d, 1
            proj = r * ((r @ u) / (r @ r))
            expected = 0.99 * p + 0.1 * (proj + 1.25 * (u - proj)) / divisor
            opt = OrbitalAdamW([p], center="origin", strength=1., mode="scale",
                               tangential_gain=1.25, lr=0.1, weight_decay=0.1, placement=placement)
            opt.step()
            close(p, expected, rtol=1e-14, atol=1e-14)

    def test_matched_controls(self):
        outputs = {}
        initial = torch.tensor([1., 0.], dtype=F64)
        raw = initial.new_tensor([0.3, 0.1])
        for mode in ("angular", "equal_norm", "matched"):
            p = initial.clone()
            opt = AngularMomentumSGD([p], strength=1., momentum=0, lr=1,
                                     center="origin", mode=mode, target="fixed")
            opt.state[p]["budget"] = p.new_tensor(0.15)
            p.grad = -raw
            opt.step()
            outputs[mode] = p - initial
        close(outputs["angular"], raw.new_tensor([0.3, 0.15]))
        close(outputs["equal_norm"].norm(), raw.norm())
        close(outputs["matched"].norm(), outputs["angular"].norm())
        close(angular_momentum(outputs["angular"], outputs["equal_norm"]), raw.new_zeros(()))
        close(angular_momentum(raw, outputs["matched"]), raw.new_zeros(()))

    def test_displacement_and_normalized_units(self):
        results = {}
        for units in ("normalized", "displacement"):
            p = torch.tensor([1., 0.], dtype=F64)
            opt = OrbitalAdamW([p], lr=0.2, strength=1., betas=(0., 0.),
                               weight_decay=0., center="origin", units=units, target="fixed")
            p.grad = p.new_tensor([0., -1.])
            opt.step()
            opt.param_groups[0]["lr"] = 0.1
            before = p.clone()
            opt.step()
            results[units] = angular_momentum(before, p - before)
        close(results["normalized"] * 2, results["displacement"])

    def test_relu_permutation_and_scale_dependence(self):
        # Two hidden units. Each row holds the incoming vector and outgoing coefficient.
        x = torch.tensor([[1., 0.5], [0.2, -0.7], [0.5, 0.9]], dtype=F64)
        w = torch.tensor([[0.7, 0.2, -0.5], [-0.4, 0.9, 0.3]], dtype=F64)
        scaling = w.new_tensor([[3., 3., 1/3], [0.5, 0.5, 2.]])

        def predict(p):
            return (x @ p[:, :2].T).relu() @ p[:, 2]

        for strength in (0., 0.5):
            params = [w.clone().requires_grad_(), w.flip(0).requires_grad_(),
                      (w * scaling).requires_grad_()]
            opts = [OrbitalAdamW([p], lr=.01, weight_decay=0., strength=strength) for p in params]
            close(predict(params[0]), predict(params[2]))
            for _ in range(8):
                for p, opt in zip(params, opts, strict=True):
                    opt.zero_grad()
                    (predict(p) - 0.1).square().sum().backward()
                    opt.step()
                close(params[0], params[1].flip(0), atol=1e-12, rtol=1e-12)
            self.assertGreater((predict(params[0]) - predict(params[2])).norm().item(), 1e-3)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
class CUDA(unittest.TestCase):
    def test_cpu_cuda_parity(self):
        for dtype, tolerance in [(F64, 5e-12), (torch.float32, 5e-5)]:
            for cls, options in [(OrbitalSGD, {}), (AngularMomentumSGD, {}),
                                 (OrbitalCayley, {}), (OrbitalAdamW, {}),
                                 (OrbitalAdamW, {"placement": "metric"}),
                                 (OrbitalAdamW, {"grouping": "group"})]:
                params = [torch.linspace(-.7, .4, 127, dtype=dtype), torch.ones(5, dtype=dtype)]
                gpu = [p.cuda() for p in params]
                opts = [cls(ps, lr=0.01, total_steps=18, schedule="cosine", **options)
                        for ps in (params, gpu)]
                for i in range(18):
                    for cpu_p, gpu_p in zip(params, gpu, strict=True):
                        cpu_p.grad = (cpu_p * (i + 1) + 0.3).cos()
                        gpu_p.grad = cpu_p.grad.cuda()
                    for opt in opts:
                        opt.step()
                close(params, [p.cpu() for p in gpu], atol=tolerance, rtol=tolerance)

    def test_cuda_zero_strength(self):
        for dtype in (torch.float32, F64):
            ref = torch.linspace(-.85, .7, 101, device="cuda", dtype=dtype)
            trial = ref.clone()
            adam = torch.optim.AdamW([ref])
            zero = OrbitalAdamW([trial], strength=0)
            for i in range(20):
                ref.grad = trial.grad = torch.sin((i + 1) * ref)
                adam.step()
                zero.step()
            tolerance = 8 * torch.finfo(dtype).eps
            close(ref, trial, rtol=tolerance, atol=tolerance)

    def test_autocast(self):
        model = torch.nn.Linear(16, 4, device="cuda")
        opt = OrbitalAdamW(model.parameters())
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        data = torch.ones(32, 16, device="cuda")
        for _ in range(4):
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(data).float().square().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        for p in model.parameters():
            self.assertEqual(opt.state[p]["step"], 4)
            self.assertEqual(opt.state[p]["exp_avg"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(p).all())
