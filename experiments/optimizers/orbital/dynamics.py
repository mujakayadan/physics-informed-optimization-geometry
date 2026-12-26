"""Finite precision checks and unit-mass harmonic oscillator diagnostics."""
import math

import numpy as np
import torch

from records import OUT, environment, hashes, save
from pathlib import Path


def wedge(r, u):
    # Components for a fixed 5D verification problem only.
    return torch.stack([r[i]*u[j]-r[j]*u[i] for i in range(len(r)) for j in range(i)])


def verify(dtype):
    gen = torch.Generator().manual_seed(19)
    errors = {}
    for _ in range(100):
        r, v, g, dc, dc0 = torch.randn((5, 5), generator=gen, dtype=dtype)
        u = .9*v - .03*g
        w = v-dc0
        a = dc - .9*dc0
        e = r/r.norm()
        tang = v-(v@e)*e
        radial = v-tang
        residuals = {
            "gram": wedge(r,v).square().sum()-((r@r)*(v@v)-(r@v)**2),
            "orthogonality": radial@tang,
            "reconstruction": radial+tang-v,
            "absolute": wedge(r+u-dc,u) - (.9*wedge(r,v)-.03*wedge(r,g)-wedge(dc,u)),
            "relative": wedge(r+u-dc,u-dc) - (.9*wedge(r,w)-.03*wedge(r,g)-wedge(r,a)),
            "central": wedge(r+.9*v-.01*r,.9*v-.01*r)-.9*wedge(r,v),
        }
        for name, residual in residuals.items():
            errors[name] = max(errors.get(name, 0.), float(residual.abs().max()))
    if max(errors.values()) > 1000 * torch.finfo(dtype).eps:
        raise ArithmeticError(errors)
    return errors


def oscillator(method, speed, steps=1000, h=.08):
    x = np.array([1., 0.])
    v = np.array([0., speed])
    rows = []
    for k in range(steps+1):
        r = np.linalg.norm(x)
        j = x[0]*v[1] - x[1]*v[0]
        rows.append([k*h, *x, *v, r, j, (v@v+x@x)/2])
        if method == "euler":
            x, v = x+h*v, v-h*x
        elif method == "leapfrog":
            v -= .5*h*x
            x += h*v
            v -= .5*h*x
        else:
            proposed = .98*v-h*x
            # Exact reference experiment, initialized with an external transverse impulse.
            er = x/max(r,1e-30)
            tangent = proposed - er*(er@proposed)
            strength = {"damped": 0., "fixed": 1.,
                        "annealed": .5*(1+math.cos(math.pi*k/steps))}[method]
            v = proposed + strength*(min(2.,speed/max(r*np.linalg.norm(tangent),1e-30))-1)*tangent
            x += h*v
    values = np.array(rows)
    if method == "leapfrog":
        np.testing.assert_allclose(values[:,6],speed,rtol=1e-12)
    if method == "damped":
        np.testing.assert_allclose(values[:,6],speed*.98**np.arange(steps+1),atol=1e-13)
    return dict(trace=rows, max_energy_change=float(abs(values[:,7]-values[0,7]).max()),
                min_radius=float(values[:,5].min()), final_radius=float(values[-1,5]),
                final_J=float(values[-1,6]))


if __name__ == "__main__":
    save(OUT/"dynamics.json",dict(environment=environment(), code=hashes(Path(__file__).resolve()),
        errors={str(dtype):verify(dtype) for dtype in (torch.float32,torch.float64)},
        fields=["time","x","y","vx","vy","radius","signed_J","energy"],
        oscillator={f"{name}-{speed}":oscillator(name,speed) for speed in (.4,1.)
                    for name in ("euler","leapfrog","damped","fixed","annealed")}))

