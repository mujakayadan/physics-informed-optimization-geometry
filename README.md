# Physics-Informed Optimization Geometry

[![Lean 4 Verification](https://github.com/mujakayadan/physics-informed-optimization-geometry/actions/workflows/lean.yml/badge.svg)](https://github.com/mujakayadan/physics-informed-optimization-geometry/actions/workflows/lean.yml)
[![CI Invariants](https://github.com/mujakayadan/physics-informed-optimization-geometry/actions/workflows/ci.yml/badge.svg)](https://github.com/mujakayadan/physics-informed-optimization-geometry/actions/workflows/ci.yml)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25536964.svg)](https://doi.org/10.5281/zenodo.25536964)

**Machine-Checked Invariants (Lean 4), Symplectic-Foliation Dynamics, and Multi-Seed Empirical Benchmarks**

- **Author:** Muja Kayadan
- **Paper (Zenodo Concept DOI):** [10.5281/zenodo.25536964](https://doi.org/10.5281/zenodo.25536964) (Version DOI: [10.5281/zenodo.25541331](https://doi.org/10.5281/zenodo.25541331))
- **Manuscript:** [`paper/main.pdf`](paper/main.pdf) | [`paper/main.tex`](paper/main.tex)

Geometric operators from classical and statistical physics, including skew-symmetric drifts, symplectic integrators, gauge projections, determinantal repulsion, foliation lapse throttling, and spectral coarse-graining, frequently motivate neural network optimizers and regularizers. Translating continuous physical structure into discrete training algorithms can silently break the invariants that motivate those methods.

This repository audits physics-informed optimization geometry under a three-tier verification ledger (`Formal`, `Empirical`, and `Bridge`). Every geometric invariant is machine-checked in Lean 4, every algorithmic claim is tested in controlled multi-seed PyTorch ablations that report both wins and negative results, and every link to companion 11D and 5D foliation papers is stated with explicit mathematical boundaries.

## Residual stability

The [stability paper](paper/stability/main.pdf) and [LaTeX source](paper/stability/main.tex) test whether matched magnetic rotations with a foliation lapse can help at three future checkpoints. The [selector](src/stability.py) scores steps 3 and 12, then audits both signs at step 24. See the [protocol](experiments/optimizers/stability/protocol.md) and [paired records](experiments/optimizers/stability/results/). Use the continuation environment and an empty results directory in a separate checkout for fresh training. Analysis alone validates the archived grid.

```powershell
$study = "experiments/optimizers/stability"
uv run --frozen python "$study/benchmark_stability.py"
uv run --frozen python "$study/analyze.py"
uv run --frozen python paper/stability/figures/plot.py
```

The six companion papers use per-directory publication metadata for the portfolio importer. The website pins the research commit in CI and deployment. Update both pins when publishing a revision. The optional notification workflow calls the portfolio dispatcher when the repository variable `NOTIFY_BLOG` is `true` and the repository secret `BLOG_DISPATCH_TOKEN` is configured.

## Continuation-aware residual steering

The [manuscript](paper/continuation/manuscript.pdf) and [TeX source](paper/continuation/manuscript.tex) evaluate a binary choice between the AdamW proposal and a guided residual correction. The [forecaster](src/continuation.py) copies model and optimizer states, simulates three common future training batches and compares losses on another training batch. The [protocol](experiments/optimizers/continuation/protocol.md) specifies each baseline and the separate three- and twelve-step validation audits.

Use the symmetry study environment and datasets. To reproduce training, start with an empty results directory in a separate checkout. Completed jobs resume when configuration and source bytes match. The analysis command alone checks the [archived records](experiments/optimizers/continuation/results/) and regenerates the paired training, prediction and persistence tables.

```powershell
$study = "experiments/optimizers/continuation"
uv run --frozen python "$study/benchmark_future.py"
uv run --frozen python "$study/analyze.py"
```

## Multi-step residual steering

The [paper](paper/temporal/manuscript.pdf) and [TeX source](paper/temporal/manuscript.tex) test whether agreement with past training gradients identifies useful times to steer. The [implementation](src/temporal.py) reprojects the moving average into the current residual space before comparing directions. The [protocol](experiments/optimizers/temporal/protocol.md) specifies ten paired seeds, an offline coefficient replay control and a separate validation experiment that follows the effect of one correction for 50 updates.

Use the symmetry study environment and datasets. The [results](experiments/optimizers/temporal/results/) contain per-run traces, paired estimates and validation branches. With an empty results directory in a separate checkout, run the following commands. The training script skips matching completed records and checks source hashes before resuming. Run the analysis alone to check the archived training grid and rebuild the summary tables.

```powershell
$study = "experiments/optimizers/temporal"
uv run --frozen python "$study/benchmark_temporal.py"
uv run --frozen python "$study/analyze.py"
uv run --frozen python "$study/continuation.py"
```

## Cross-minibatch residual steering

Read the [paper](paper/residual/manuscript.pdf), [TeX source](paper/residual/manuscript.tex) and [experiment design](experiments/optimizers/residual/protocol.md). The [intervention](src/residual.py) changes only the residual of a proposed AdamW step. One batch supplies a slope to preserve and another supplies a direction. The Lean proof gives a sufficient transfer condition for a third gradient.

Reuse the symmetry environment and datasets below. The [recorded evidence](experiments/optimizers/residual/results/) includes seed traces, per-epoch counterfactual probes, paired differences, synthetic data and separately sampled device telemetry. To recompute the study use an empty residual results directory in a separate checkout. A matching training job resumes at the first incomplete seed. Run the replication after the primary benchmark because it reads the locked Fashion configurations. Use the same platform and source bytes to resume partial jobs.

```powershell
$study = "experiments/optimizers/residual"
uv run --frozen python -m unittest discover -s tests
uv run --frozen python "$study/transfer.py"
uv run --frozen python "$study/benchmark_residual.py"
uv run --frozen python "$study/confirm.py"
uv run --frozen python "$study/analyze.py"
```

The analysis checks source digests and all three experiment grids. The confirmation rows are separate Fashion seeds. Accuracy differences are in proportions, and probe gains are uncorrected minus corrected validation cross-entropy. Use ops-latex preview and render with the absolute manuscript source path to compile the PDF.

## Symmetry-aware exploration

The [paper](paper/symmetry/manuscript.pdf) and [LaTeX source](paper/symmetry/manuscript.tex) study the decomposition of an AdamW displacement into a known gauge direction, a signed gradient component and a residual. [SymmetryAdamW](src/symmetry.py) projects a single homogeneous interface and optionally rotates the residual. Each input channel must have one compensated output path. Passing a GELU or an uncompensated skip connection violates the symmetry assumption. The method uses a single dense FP32 or FP64 group, with autocast supported for model evaluation.

Run from the repository root with the [orbital environment and data caches](paper/orbital/protocol.md). Keep the [recorded outcomes](experiments/optimizers/symmetry/results/) intact. Use a separate checkout with an empty symmetry results directory for fresh runs. A matching completed training configuration is skipped. Resume at seed boundaries on the same platform with identical source bytes.

```powershell
$study = "experiments/optimizers/symmetry"
uv run --frozen python -m unittest discover -s tests
uv run --frozen python "$study/probe.py"
uv run --frozen python "$study/prediction.py"
uv run --frozen python "$study/benchmark.py"
uv run --frozen python "$study/analyze.py"
```

The CPU probes measure finite-step errors and sample derivatives. The CUDA runner executes five arms on seeds 8100–8104 with a fixed training holdout. Each image task uses one common architecture across arms. The analysis checks fingerprints and run counts, then writes per-run, summary and paired CSV and JSON tables. Accuracy and paired changes use proportions. Geometry statistics divide sums of squared component norms by total squared interface displacement. The signed slope change divides the summed gradient work difference by the product of concatenated gradient and proposal norms. Device-wide telemetry in `device.csv` was sampled separately with NVIDIA SMI every 15 seconds. To compile the paper, run ops-latex preview and render on the absolute manuscript source path with pdfLaTeX, keeping `related.tex` alongside it.

## Orbital optimization study

The [research report](paper/orbital/report.md) compares explicit angular control with AdamW and ordinary momentum. See the [optimizer API](paper/orbital/algorithms.md), [derivations and proof ledger](paper/orbital/theory.md), [literature matrix](paper/orbital/related.md) and [reproduction guide](paper/orbital/protocol.md). All orbital runs and figures live under [experiments/optimizers/orbital](experiments/optimizers/orbital/) and [paper/orbital](paper/orbital/). The original manuscript and its data have separate paths.

## What Is Verified

### 1. Formal Invariants (Lean 4.36 + Mathlib 4)

The [`lean/CosmicLossGeometry/`](lean/CosmicLossGeometry/) library contains **200 machine-checked public theorems** across eleven modules. It builds with zero errors, zero warnings, and zero `sorry`, using only standard Lean foundations (`propext`, `Classical.choice`, `Quot.sound`).

- [`Magnetic.lean`](lean/CosmicLossGeometry/Magnetic.lean) (13 theorems): skew-symmetric zero work $\langle v, Jv\rangle = 0$, dissipation preservation, step-norm inflation $\|(I+\gamma J)g\|^2 = \|g\|^2 + \gamma^2\|Jg\|^2$, stationary-point preservation, and orthogonal Cayley norm conservation $\|R_\alpha v\| = \|v\|$.
- [`Symplectic.lean`](lean/CosmicLossGeometry/Symplectic.lean) (13 theorems): exact Fréchet Jacobians for KDK and DKD Störmer--Verlet ($\det = 1$) and Strang-split Conformal Symplectic Leapfrog ($\det = e^{-\gamma h}$, independent of curvature).
- [`Gauge.lean`](lean/CosmicLossGeometry/Gauge.lean) (10 theorems): ReLU per-neuron and global scale-gauge invariance, AM--GM minimality of balanced-norm (Coulomb) gauge fixing, and continuous-flow Noether conservation $\|W_1(t)\|_F^2 - \|W_2(t)\|_F^2 = \mathrm{const}$.
- [`Fermionic.lean`](lean/CosmicLossGeometry/Fermionic.lean) (9 theorems): general spectral Hadamard and Pauli bounds ($0 \le \det G \le 1$) characterizing linear-dependence collapse ($\det G = 0$) and pairwise orthogonality ($\det G = 1$) on the unit sphere.
- [`FoliationPrecond.lean`](lean/CosmicLossGeometry/FoliationPrecond.lean) (12 theorems): singularity-free foliation lapse $N(g) = (1 + c\|g\|^2)^{-1/2}$ obeying $\|N(g)g\|^2 < 1/c$, Cholesky SPD preconditioning $P = LL^\top \succ 0$, and combined metric-lapse descent invariants.
- [`Orbital.lean`](lean/CosmicLossGeometry/Orbital.lean) (30 theorems) covers angular magnitude, fixed and moving centers, central integrators, damping, bounded control and the obstruction to radial collapse.
- [`Symmetry.lean`](lean/CosmicLossGeometry/Symmetry.lean) (23 theorems) covers orthogonal gauge families, signed gradient projection, residual rotation, slope correction and cancellation across samples.
- [`Residual.lean`](lean/CosmicLossGeometry/Residual.lean) (31 theorems) covers primary-slope preservation, two-budget optimality, matched controls, oracle regret and conditional transfer.
- [`Temporal.lean`](lean/CosmicLossGeometry/Temporal.lean) (16 theorems) covers causal history, projected agreement, the covariance criterion for timing and a conditional terminal loss bound.
- [`Continuation.lean`](lean/CosmicLossGeometry/Continuation.lean) (18 theorems) covers paired rollouts, forecast errors, binary regret and the terminal loss certificate.
- [`Stability.lean`](lean/CosmicLossGeometry/Stability.lean) (25 theorems) covers opposite skew rotations, lapse bounds, equal turn cost, worst-case selection and conditional persistence.

### 2. Multi-Seed PyTorch Benchmarks

Operator implementations live in [`src/optimizers.py`](src/optimizers.py) and [`src/structure.py`](src/structure.py). Benchmark runners and verified JSON/CSV results live in [`experiments/optimizers/`](experiments/optimizers/) and [`experiments/structure/`](experiments/structure/).

- **Suite 0 (Operator Invariants):** Double-precision (`float64`) checks exercise the original PyTorch operators to machine precision ($0.00$ to $1.78\times 10^{-15}$). Over 200 momentum steps at $\beta=0.9, \alpha=0.6$, explicit Euler velocity updates blow up to $1.57\times 10^5$, while exact Cayley rotation decays to $6.94\times 10^{-9}$.
- **Suite 1 (Magnetic Optimizers & Non-Reversible Langevin):** Block-skew coupling cuts 20D anisotropic equilibration steps by $12.0\times$ and slow-mode IACT by $5.7\times$. Cosine-annealed gradient-aligned Cayley momentum beats SGD+Momentum across curved ravines and saddles, reduces CIFAR-10 Hessian $\lambda_{\max}$ by $21.4\%$, and eliminates the $100\%$ NaN blow-up of explicit Euler at $\alpha=0.55$. Arbitrary fixed-block $J$, however, degrades deterministic momentum.
- **Suite 2 (Conformal Symplectic Leapfrog & FLASO):** Across $\{1\times\text{--}8\times\}$ learning rates on unnormalized networks, FLASO holds $0\%$ divergence at $8\times$ LR (compared with $100\%$ divergence for Heavy-Ball, Nesterov, and CSL, and $33\%$ for cap-matched clipping on Fashion-MNIST). On CIFAR-10 at $8\times$ LR, FLASO reaches the highest accuracy among all six tested arms ($70.52\pm 0.67\%$ vs. $68.32\pm 2.11\%$ clipping and $63.54\pm 2.94\%$ AdamW) and lowers convergence Hessian trace by $2.3\text{--}4.4\times$ relative to AdamW. At moderate learning rates on smooth convex quadratics and Fashion-MNIST, AdamW retains higher raw accuracy.
- **Suite 3 (11D Foliation Bridge: Cholesky-Lapse Metric Discovery):** On ill-conditioned Schwarzschild and Gullstrand--Painlevé geodesic discovery ($\kappa > 10^{10}$), Cholesky-Lapse reaches $10^{-6}$ residual in $2.8\text{--}19.6$ steps compared with $425\text{--}623$ steps for Adam. On out-of-distribution strong-field neural metric recovery, Cholesky-Lapse(BFGS) cuts $f(r)$ MAE by $4.2\times$ and training loss by $126\times$ relative to Adam.
- **Suite 4 (Weight-Space Gauge Fixing & LMC):** Function-preserving Coulomb gauge fixing rescues gauge-imbalanced SGD from NaN collapse ($23.5\% \to 88.3\%$), improves pure-ReLU CIFAR-10 accuracy by $+2.0\text{--}2.7\%$ while cutting gauge-orbit update energy up to $17\times$, and removes $100\%$ of artificial gauge-drifted LMC loss barriers ($0.281 \to 0.000$) without retraining. On LayerNorm ConvNets, radial constraints increase direct fork barrier variance.
- **Suite 5 (Fermionic Slater Repulsion in Sparse Top-2 MoE):** L2-normalized Slater log-det repulsion reduces expert cosine similarity by $3.5\times$ ($0.219 \to 0.062$, effective rank $7.99/8.0$) and attention-head cosine by $1.8\times$. Pure-fermionic dual expert and router repulsion eliminates dead experts ($3.1\% \to 0.0\%$) without Switch load balancing. On short 450-step runs, validation-loss gains sit within roughly $1\sigma$ at $2\text{--}4\times$ wall-clock cost.
- **Suite 6 (RG Spectral Relevance Pruning):** Exact scale-gauge-invariant bilinear RG scores survive extreme gauge distortion ($84.4\%$ vs. $10.0\%$ magnitude collapse and $73.1\%$ Taylor at $70\%$ sparsity). On normalized ConvNets, global thresholding suffers from $\mathcal{O}(1/(H_\ell W_\ell))$ conv gradient scaling, which layer-wise thresholding fixes.

### 3. Structural Bridges and Mathematical Boundaries

Section 4 of [`paper/main.pdf`](paper/main.pdf) documents four exact algebraic links to [11D Foliation-Preserving Unification](https://doi.org/10.5281/zenodo.24988094) and two mathematical boundaries with [5D Static Foliation Electrodynamics (5D-SFED)](https://doi.org/10.5281/zenodo.24988092). In particular, Proposition 6 proves that classical SGD or Langevin noise on nonnegative intensities obeys $g^{(2)}(0) = 1 + \mathrm{Var}(I)/\mathbb{E}[I]^2 \ge 1$ and cannot cross the quantum antibunching threshold $g^{(2)}(0) < 1$.

## Quick Start

```bash
git clone https://github.com/mujakayadan/physics-informed-optimization-geometry.git
cd physics-informed-optimization-geometry
```

### 1. Check All 200 Lean 4 Theorems

Install [elan](https://github.com/leanprover/elan) (which reads `lean/lean-toolchain` and fetches `leanprover/lean4:v4.36.0`), then build the formal library:

```bash
cd lean
lake exe cache get
lake build
```

### 2. Run the PyTorch Invariant Checks and Benchmarks

Install [uv](https://docs.astral.sh/uv/) and sync the locked Python environment (`pyproject.toml` + `uv.lock`), then run the suites from the repository root:

```bash
uv sync --locked
uv run python experiments/optimizers/exp0_invariants.py
uv run python experiments/optimizers/exp1_magnetic.py
uv run python experiments/optimizers/exp2_symplectic_flaso.py
uv run python experiments/optimizers/exp3_foliation_bridge.py
uv run python experiments/structure/run_gauge.py
uv run python experiments/structure/run_fermionic_moe.py
uv run python experiments/structure/run_rg_pruning.py
```

### 3. Rebuild Figures and the Manuscript

```bash
python paper/figures/plot_optimizers.py
python paper/figures/plot_structure.py

cd paper/figures
pdflatex -interaction=nonstopmode -halt-on-error fig1_framework.tex
pdftoppm -png -r 240 -singlefile fig1_framework.pdf fig1_framework

cd ..
pdflatex -interaction=nonstopmode -halt-on-error main.tex
biber main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Citation

```bibtex
@misc{kayadan2026optimization,
  author       = {Kayadan, Muja},
  title        = {Physics-Informed Optimization Geometry: Machine-Checked Invariants, Symplectic-Foliation Dynamics, and Empirical Benchmarks},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.25536964},
  url          = {https://doi.org/10.5281/zenodo.25536964}
}
```

If this formal library or benchmark suite is useful in your own work, consider starring the repository so others can find it.
