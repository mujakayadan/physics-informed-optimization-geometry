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

## What Is Verified

### 1. Formal Invariants (Lean 4.36 + Mathlib 4)

The [`lean/CosmicLossGeometry/`](lean/CosmicLossGeometry/) library contains **57 machine-checked public theorems** across five modules. It builds with zero errors, zero warnings, and zero `sorry`, using only standard Lean foundations (`propext`, `Classical.choice`, `Quot.sound`).

- [`Magnetic.lean`](lean/CosmicLossGeometry/Magnetic.lean) (13 theorems): skew-symmetric zero work $\langle v, Jv\rangle = 0$, dissipation preservation, step-norm inflation $\|(I+\gamma J)g\|^2 = \|g\|^2 + \gamma^2\|Jg\|^2$, stationary-point preservation, and orthogonal Cayley norm conservation $\|R_\alpha v\| = \|v\|$.
- [`Symplectic.lean`](lean/CosmicLossGeometry/Symplectic.lean) (13 theorems): exact Fréchet Jacobians for KDK and DKD Störmer--Verlet ($\det = 1$) and Strang-split Conformal Symplectic Leapfrog ($\det = e^{-\gamma h}$, independent of curvature).
- [`Gauge.lean`](lean/CosmicLossGeometry/Gauge.lean) (10 theorems): ReLU per-neuron and global scale-gauge invariance, AM--GM minimality of balanced-norm (Coulomb) gauge fixing, and continuous-flow Noether conservation $\|W_1(t)\|_F^2 - \|W_2(t)\|_F^2 = \mathrm{const}$.
- [`Fermionic.lean`](lean/CosmicLossGeometry/Fermionic.lean) (9 theorems): general spectral Hadamard and Pauli bounds ($0 \le \det G \le 1$) characterizing linear-dependence collapse ($\det G = 0$) and pairwise orthogonality ($\det G = 1$) on the unit sphere.
- [`FoliationPrecond.lean`](lean/CosmicLossGeometry/FoliationPrecond.lean) (12 theorems): singularity-free foliation lapse $N(g) = (1 + c\|g\|^2)^{-1/2}$ obeying $\|N(g)g\|^2 < 1/c$, Cholesky SPD preconditioning $P = LL^\top \succ 0$, and combined metric-lapse descent invariants.

### 2. Multi-Seed PyTorch Benchmarks

Operator implementations live in [`src/optimizers.py`](src/optimizers.py) and [`src/structure.py`](src/structure.py). Benchmark runners and verified JSON/CSV results live in [`experiments/optimizers/`](experiments/optimizers/) and [`experiments/structure/`](experiments/structure/).

- **Suite 0 (Operator Invariants):** Double-precision (`float64`) checks confirm all Lean 4 invariants on the PyTorch operators to machine precision ($0.00$ to $1.78\times 10^{-15}$). Over 200 momentum steps at $\beta=0.9, \alpha=0.6$, explicit Euler velocity updates blow up to $1.57\times 10^5$, while exact Cayley rotation decays to $6.94\times 10^{-9}$.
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

### 1. Check All 57 Lean 4 Theorems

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
