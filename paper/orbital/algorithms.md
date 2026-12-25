# Orbital optimizers

The testable intervention is a change to the tangential component of a proposed step. Estimated centers, gradient torque, weight decay, adaptive scaling and stochastic gradients all affect the observed angular momentum. A controlled proposal magnitude gives no conservation guarantee for the trajectory.

## Reproduce the implementation checks

Use the repository's locked Python environment from the repository root.

```powershell
python -m unittest discover -s tests -p test_orbital.py -v
```

The CUDA checks skip when CUDA is unavailable. The CPU checks include analytical projection and torque identities, center transport, group equivalence, schedule endpoints, deterministic checkpoint continuation, gain limits, AdamW reference updates, and permutation and scaling tests on a two-unit ReLU network. The small wedge oracle is confined to the tests. No optimizer constructs a bivector matrix.

## Training interface

```python
from src.orbital import OrbitalAdamW

optimizer = OrbitalAdamW(
    model.parameters(), lr=0.002, weight_decay=0.01, center="ema",
    ema=0.95, strength=0.25, rho=0.99, max_gain=2.0,
    schedule="cosine", total_steps=epochs * len(train_loader),
)
```

Call `optimizer.zero_grad()`, evaluate the loss, call `loss.backward()` and `optimizer.step()`. The optional closure runs with gradients enabled. For the training-best center pass `optimizer.step(loss=loss.detach())` or use a closure. Supply only the current pre-update training loss. Parameter groups can override any controller setting. The time schedule counts optimizer calls per group and the Adam bias correction counts available gradients per parameter. Use a PyTorch learning-rate scheduler independently of the controller schedule. Restore the model, optimizer and scheduler states together.

## Controller definitions

Use one Euclidean block per parameter tensor by default. Set `grouping="group"` to treat all active tensors in a group as one vector. Each such group must have a single device and dtype. Missing gradients exclude those parameters for that call. For changing active sets the historical target then compares different subspaces. Keep the active set fixed when interpreting angular momentum.

Given a displacement $r=x-c$ and a proposal $u$, define

$$
e=r/\|r\|,\quad u_r=(e^\top u)e,\quad t=u-u_r,\quad J=\|r\|\|t\|.
$$

The default angular rule sets $B=0$ initially. A valid proposal with $B=0$ seeds $J^*=J$. Subsequent targets are

| Target | Formula | Stored budget after a valid proposal |
| --- | --- | --- |
| decay | $\rho B$ | $bJ$ |
| adaptive | $\rho B+(1-\rho)J$ | $bJ$ |
| fixed | $B$ | first valid $J$ |

The proposed update is

$$
b=1+\lambda\left[\min(G,J^*/J)-1\right],\qquad
u'=(1+\lambda(a-1))u_r+b\,t.
$$

Here $G$ is `max_gain` (2), $a$ is `radial_gain` (1), $\rho=0.99$ and $0\le\lambda\le1$ is scheduled strength (0.25 initially). The bound $\|u'\|\le\max(1,a,G)\|u\|$ follows by orthogonality. It allows kinetic energy to increase. A fixed target with strength 1 attains that target only on valid proposals where the cap permits it. The budget refers to the controller output before weight decay, center transport and conversion back from controller coordinates. The controls that change norms or directions also carry the budget of this intermediate proposal. A zero stored budget restarts on the next valid proposal, including when $\rho=0$ and a hard constraint zeroed the tangent. Even constant strength does not imply constant $J$.

Radius at most `geom_eps` ($10^{-12}$) or tangential speed at most that threshold plus $8\,\epsilon_{\rm machine}\|u\|$ disables angular rescaling and plane rotation. Degenerate steps retain the budget. A single scalar block bypasses the controller. No spontaneous tangent is created. At zero radius the decomposition helper reports $(0,u)$ as a convention. The default angular controller has no effect on a central isotropic trajectory starting at rest in exact arithmetic. This makes such a trajectory an important null control.

## Variant and control map

| Class or mode | Operation | Interpretation |
| --- | --- | --- |
| OrbitalSGD | $u=\beta v-\eta g$, then scale radial and tangent by independently blended gains | Linear anisotropic scaling conditional on the center. No separate magnitude target |
| AngularMomentumSGD | Same heavy-ball proposal followed by the angular rule | The corrected displacement becomes the next velocity |
| OrbitalAdamW | Bias-corrected Adam proposal followed by the angular rule | Adam moments use original gradients. The correction changes the parameter path |
| OrbitalCayley | Heavy-ball proposal rotated by $2\arctan\lambda$ in the oriented radial and tangent plane | Preserves speed to floating-point accuracy. Generally changes $J$ |
| SymplecticOrbital | Two gradient evaluations, velocity Verlet, symmetric scalar damping | Exact central-force angular contraction in exact arithmetic with a fixed center |
| scale | Blends toward radial gain $a$ and tangential gain 1.1 by default | Explicit gain control |
| radial, tangential | Blend toward the named projection | Pure projections require strength 1 and valid radius |
| random | Cayley plane formed by a fixed seeded Gaussian axis and the current proposal | Random-axis control. No Haar-distributed full rotation |
| matched | Original direction at corrected length | Tests length alone |
| equal_norm | Corrected direction at original length | Tests direction alone |
| track | Compute the center and base optimizer step | Same path as strength 0, with center tracking overhead |

For the last two norm controls a near-zero source vector falls back to the reference vector. In the angular and scale modes, for fixed gains and a fixed center the linear operator is $bI+(a-b)ee^\top$ at full strength. Constant radial and tangential gains therefore amount to projection-based scaling. The angular controller differs through its stateful, proposed-step-dependent gain. OrbitalCayley acts on the proposed velocity after the gradient kick. The existing velocity-Lorentz baseline acts on the previous velocity before the kick. Both the plane and the operation order change.

## AdamW coordinates and decay

Let $D=\operatorname{diag}(\sqrt{\hat s}+\epsilon)$ and $m=\hat m$. In normalized units the controller uses the following input and converts its output $z$ to a parameter step.

| Placement | Controller radius | Controller proposal | Step |
| --- | --- | --- | --- |
| post, default | $r$ | $-D^{-1}m$ | $\eta z$ |
| pre | $r$ | $-m$ | $\eta D^{-1}z$ |
| metric | $D^{1/2}r$ | $-D^{-1/2}m$ | $\eta D^{-1/2}z$ |

The metric option measures the Gram determinant with inner product $x^\top D y$. This diagonal metric changes with the history. The scalar budget does not transport earlier bivectors between metrics. Bounds on a controller-space update need not hold unchanged after conversion with a poorly conditioned $D$.

With `units="displacement"`, move the factor $\eta$ from the output to the input proposal. A learning-rate decrease reduces $J$ in displacement units and may invite compensating gain. Normalized units let an external rate decay shrink the whole update. All variants except Verlet use decoupled weight decay, $x^+=(1-\eta w)x+\Delta$. For a non-origin center $r\wedge(-\eta w x)=-\eta w\,r\wedge c$. The decay is purely radial only when $r$ and $c$ are collinear. Even an equivariant center cannot undo an origin-dependent decay term. Heavy-ball displacements retain momentum at zero learning rate, unlike an SGD buffer in gradient units. The two conventions agree at constant learning rate and zero decay under matching initialization.

## Centers and schedules

- **origin, initial, oracle** use zero, the parameter at first use, or a supplied tensor of the same shape, respectively. The oracle is for diagnostics with one parameter tensor per group.
- **ema** starts at $c_0=x_0$ and advances to $c_{k+1}=\alpha c_k+(1-\alpha)x_{k+1}$ with $\alpha=0.95$. **polyak** averages the initial position and all successive positions. Both include the current iterate before the next proposal.
- **best** uses the pre-step parameter at the lowest supplied training loss, including the current loss. Minibatch fluctuations can make this estimate noisy.
- **quadratic** uses the scalar secant $(\Delta x^\top\Delta g)/\|\Delta x\|^2$ per tensor. **diagonal** uses the elementwise analogue. The estimated displacement is $g/h$ for positive secant curvature above the floor, zero otherwise, clipped to norm $\max(1,\|x\|)$. The absolute trust radius and coordinatewise secant can break invariance. Neither estimates a full Hessian.
- **constant**, **linear**, **cosine** and **exponential** multiply strength by $1$, $1-z$, $(1+\cos(\pi z))/2$ or $(e^{5(1-z)}-1)/(e^5-1)$, respectively, with $z$ clipped to $[0,1]$ from the zero-based step divided by $T-1$. Supply $T\ge2$ for the three decaying schedules.
- **gradient** and **curvature** multiply strength by $s/(s+\mathrm{EMA}(s))$ with a denominator floor. Signals are gradient norm and the secant ratio $\|\Delta g\|/\|\Delta x\|$, respectively. The latter is a noisy directional proxy, especially under minibatch changes.

## Integrator, precision and computational cost

For SymplecticOrbital, `lr` is the time step $h$ and `momentum` is the damping factor $\beta$. Set the initial velocity in `optimizer.state[p]["velocity"]` if needed. The default is zero. Use a deterministic closure that clears gradients and evaluates and differentiates the same objective with a fixed active parameter set on both calls. The optimizer returns the first loss.

$$
v_{1/2}=\sqrt{\beta}\,v-\tfrac h2g(x),\quad
x^+=x+h v_{1/2},\quad
v^+=\sqrt{\beta}\left(v_{1/2}-\tfrac h2g(x^+)\right).
$$

For radial endpoint gradients both kicks have zero torque. Drift preserves the wedge and the two damping factors multiply it by $\beta$. With unit damping the map is symplectic for a smooth fixed potential. The step need not conserve the true energy.

Dense real gradients are required. Use FP32 parameters with autocast and gradient scaling for mixed-precision training. Direct FP16 or BF16 parameters use FP32 master weights and optimizer state. Their zero-strength reference is FP32 arithmetic followed by rounding to the parameter dtype. Checkpoint restoration retains master precision. `check_finite=True` enables explicit checks that can synchronize a GPU. Use this in diagnostics.

Work and memory are linear in the number of coordinates. No full parameter concatenation is needed. The common angular path reduces radius, radial projection, tangent speed and full speed per active block. The tensor-wise implementation launches many small kernels for small parameters. The group path aggregates reduced scalars and keeps all proposals live until the shared gain is available. EMA-centered OrbitalAdamW holds three persistent floating-point coordinate arrays (two Adam moments and the center), plus scalar budgets per block. Half-precision parameters add master weights. Secant centers, curvature schedules and the random axis need further state.


## Numerical stress protocol

The radial-plane Cayley implementation projects the computed tangent once more against the radial unit vector before normalization. This controls roundoff amplification when the proposed velocity is almost radial. The stress test uses 32 coordinates, CPU generator seed 3291, 100 independent normal pairs per amplitude and each dtype, with amplitudes from $10^{-3}$ down to $10^{-13}$. It requires relative speed error within eight machine epsilons. Degenerate planes count as identity steps. This is a test of substep speed alone.

## Isolated CUDA profile

Run `python experiments/optimizers/orbital/profile_steps.py` on an idle CUDA device from the repository root. The script writes and resumes `experiments/optimizers/orbital/results/profile_steps.json`, retaining raw trial measurements, configuration and source hashes. A conflicting protocol or code fingerprint raises an error.

Each trial updates 1,048,576 FP32 coordinates in one or eight equal tensors, alternating two preallocated gradient sets. All four methods share inputs within each of five seeds (50–54). A seeded shuffle controls execution order. Each trial uses six warmup and 20 measured steps. The zero-strength path includes EMA tracking. The angular and matched paths use constant strength 0.25 and default post-scaling settings. Additional methods or schedules would need their own profile.

CUDA events span the stream interval, including stalls waiting for work. Wall time runs through synchronization. The enqueue interval includes Python dispatch and any host blocking, so it cannot isolate kernel-launch cost. The profile excludes forward and backward passes, data loading and gradient computation. State bytes count CUDA tensors persisted by the optimizer. Peak extra allocation measures the PyTorch CUDA allocator high-water mark over the measured interval above the initial parameter and gradient allocation. Caching, driver memory and other applications can make device-wide memory readings differ. Confidence intervals use a two-sided Student interval across five timing trials. They describe this session and hardware. The paired summaries subtract the same seed's AdamW timing in each layout.

### Measurements on the RTX 5070

All 40 trials were finite. The table reports milliseconds per optimizer step, averaged across the five trials per row. The interval is for the paired difference in synchronized wall time relative to AdamW. The JSON includes each seed, every paired difference, all three timing endpoints and their uncertainty.

| Tensors | Method | CUDA event | Enqueue | Wall mean ± SD | Wall median | Paired Δ [95% CI] | State MiB | Peak extra MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | AdamW | 0.341 | 0.341 | 0.342 ± 0.014 | 0.342 | Reference | 8.00 | 12.00 |
| 1 | zero | 0.286 | 0.287 | 0.287 ± 0.025 | 0.284 | -0.055 [-0.094, -0.017] | 12.00 | 24.00 |
| 1 | angular | 1.304 | 1.305 | 1.306 ± 0.058 | 1.315 | +0.963 [+0.878, +1.049] | 12.00 | 36.00 |
| 1 | matched | 1.537 | 1.538 | 1.538 ± 0.056 | 1.548 | +1.196 [+1.116, +1.276] | 12.00 | 40.00 |
| 8 | AdamW | 0.446 | 0.446 | 0.447 ± 0.021 | 0.456 | Reference | 8.00 | 12.00 |
| 8 | zero | 2.006 | 2.008 | 2.008 ± 0.065 | 1.964 | +1.561 [+1.492, +1.629] | 12.00 | 13.50 |
| 8 | angular | 10.484 | 10.484 | 10.485 ± 0.342 | 10.462 | +10.038 [+9.610, +10.466] | 12.00 | 15.51 |
| 8 | matched | 12.261 | 12.263 | 12.263 ± 0.256 | 12.197 | +11.816 [+11.499, +12.132] | 12.00 | 16.01 |

The angular path uses one additional 4 MiB EMA array and one four-byte budget per tensor beyond AdamW's two moments. Splitting a fixed coordinate count into eight tensors increases the mean angular step time by a factor of 8.0 in this eager implementation. The nearly matching enqueue and wall times are consistent with substantial dispatch or host-side blocking. The measurement does not separate those effects. Tensor layout, GPU driver behavior and the proportion of time spent evaluating the network determine the end-to-end cost.
