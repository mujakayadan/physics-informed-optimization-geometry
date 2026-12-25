# Reproducing the orbital study

Start in the repository root with Python 3.13, the committed uv lockfile and the pinned Lean toolchain. The published GPU environment uses the CUDA 13.2 PyTorch build. Check that the chosen build detects the GPU before launching training. Use a separate checkout for reruns. Keep the archived `experiments/optimizers/results` directory intact for the reproduction audit. In a fresh checkout, move the orbital **results** directory aside or work in a separate copy with an empty orbital results directory to force recomputation. Identical completed configurations are skipped. Exact configuration fingerprints include checkout bytes. Run in an empty results directory after changing platforms or line endings. The verifier records both the raw SHA-256 and the digest with LF endings for portable inspection after Git checkout.

```powershell
uv sync --locked
uv run --frozen python -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
uv run --frozen python -m unittest discover -s tests -p test_orbital.py -v
Push-Location lean
lake build
Pop-Location
```

Use the torchvision caches at `data/cifar-10-batches-py` and `data/FashionMNIST`. To populate an empty cache, run the following once.

```powershell
uv run --frozen python -c "from torchvision.datasets import CIFAR10, FashionMNIST; CIFAR10('data', download=True); FashionMNIST('data', download=True)"
```

CIFAR-100 uses the ignored `data-local` cache. The [transformer protocol](language.md) identifies its text sources. The experiment runner writes strict JSON with missing/nonfinite measurements encoded as null, an explicit divergence flag where applicable, configuration and source digests, base Git revision, runtime and device. Results are committed to disk by file replacement at a seed boundary. Recovery replays an interrupted seed. Inspect any recorded OOM and free device capacity before retrying after two failures. Keep the GPU queue serial. The optional telemetry sampler in `queue_gpu.py` targets Windows and uses Tasklist and nvidia-smi. Individual Python experiment entry points also run without this sampler.

```powershell
$exp = "experiments/optimizers/orbital"
uv run --frozen python "$exp/reproduce.py" 0 1b 1a 2a 3a_areal 3a_gp 3b_neural
uv run --frozen python "$exp/bridge_replay.py"
uv run --frozen python "$exp/dynamics.py"
uv run --frozen python "$exp/queue_gpu.py" reproduce
uv run --frozen python "$exp/audit.py"
uv run --frozen python "$exp/profile_steps.py"
uv run --frozen python "$exp/synthetic.py" screen geometry main rates tuned confirm diagnostics sensitivity --workers 3
uv run --frozen python "$exp/ravine.py"
uv run --frozen python "$exp/ring.py"
uv run --frozen python "$exp/queue_gpu.py" primary language transfer stress replay
uv run --frozen python "$exp/audit.py"
uv run --frozen python "$exp/verify.py"
uv run --frozen python "$exp/summarize.py"
uv run --frozen python paper/orbital/plot_geometry.py
uv run --frozen python paper/orbital/plot_results.py
Push-Location paper/orbital
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
Pop-Location
```

## Experimental units and budgets

- **Replication.** Direct calls to the published suite functions with one seed per call. No changes to seeds, networks, augmentation, precision, convergence thresholds, optimizer factories or training loops. The order across seeds changes. The separate replay runs 2B then 2C in one process, keeping all three seeds together in the original arm-major order. Each suite is saved separately. A resumed replay skips completed suites. Neither run disables cuDNN benchmarking. Reproduction 1A uses 12,000 sampling steps per chain. In 1B the original horizons are 3,000, 3,500 and 2,000 for 2D Rosenbrock, 10D Rosenbrock and 10D saddle-ravine. In 1C each seed uses 15 epochs, 512 examples per batch, BF16 autocast and cosine learning rates. Suite 2 uses the original five LR multipliers, 1,000 quadratic steps or six epochs for each network. Suite 3 covers 800 steps each for the areal and Gullstrand–Painlevé charts and 400 for neural metric recovery on five seeds. The seed-by-seed runner uses one CPU thread. The separate bridge replay calls the published main function with the default thread count, preserving the original grouping. The field audit marks the latter with a `_default` suffix. `stress_orders.csv` aligns divergence flags and validation endpoints for both GPU orders with the archive by method, rate and seed. No orbital sampler is inferred from a deterministic optimizer.
- **Synthetic.** The configuration grid in `synthetic.py` uses float64 and the original start generator with seed 200 plus the run index. The initial 750-step screen varies one setting at a time on two objectives and seeds 10 and 11. Main compares 26 arms on the three original tasks with indices 0–4. Rate selection uses two tuning seeds and four common multipliers (0.5, 1, 1.5, 2) per method. Minimize the sum of log10 endpoint losses floored at −30, with 13 assigned on divergence. Ties favor the lower rate. Tuned comparisons use indices 20–24. Confirmation uses the same held-out indices with fixed original rates under shifts, orthogonal transformations, permutations and changes of scale. Diagnostics use indices 30–34 and 600 steps. The indefinite quadratic has no finite minimum. Its endpoint measures departure from the saddle. The follow-up sensitivity analysis uses fresh indices 40–49, both original 10D tasks, and 0.99, 1 and 1.01 times the AdamW rate. It is exploratory.
- **Ring intervention.** Follow-up on the known-center Mexican hat $(x^Tx-1)^2$, 600 steps and ten radii uniform on [1.1,1.4), seed indices 70–79. Start on the positive horizontal axis, velocity zero or (0, 0.01). Sum absolute angle increments only when both endpoints have loss at most 1e-4. The simple gain arm cancels tangential damping with a constant multiplier 1/0.95. The center is the symmetry center, not a minimum. This test isolates a mechanism under favorable assumptions.
- **Heavy-ball confirmation.** Twenty disjoint initializations (50–69) compare six methods at 3,500 steps on coupled Rosenbrock. The 5% rate control uses 0.00084. The speed control applies the same budget filter to tangential speed with the radius factor removed. The five contrasts against heavy ball use exact integer sign flips with a Holm adjustment in `ravine_holm.json`. Arm execution order rotates by seed.
- **Trace definitions.** Steps are one-based pre-update checks with the original cap and final-loss rule. A first hit need not persist. Tail statistics use the final 100 pre-update losses, excluding the endpoint. Full traces are separate 1,000-step seed-0 runs on four two-dimensional tasks, each with its own 1,000-step annealing horizon. The saddle slice is one block of the five-block objective. All plotted methods share a diagnostic EMA center with retention 0.95. Geometric velocities are actual displacements. The torque is computed from the raw gradient. Non-diagnostic CPU times exclude sampled trace construction and include optimizer overhead. CPU timing is under bounded process concurrency.
- **Neural.** Historical orbital CIFAR uses the original 50,000 training examples and official test partition for direct comparison only. Separate new runs reserve the first tenth of a seed-9103 random permutation for validation, including in confirmation. AdamW and OrbitalAdamW each try half and full base rate for five epochs on seeds 10–11. Select the highest mean final validation accuracy, scoring failures zero and ties in favor of the lower rate. Freeze before final testing. Base rates are 0.002 on CIFAR-10 and 0.0015 on Fashion-MNIST. Confirmation uses seeds 20–24, alternating arm order, with 15 and six epochs respectively. The same seed offsets and per-image CIFAR augmentation are used as in the archive. Fashion controls use three epochs at base rate on tuning seeds. CIFAR-100 uses a 3×3 stem ResNet-18 without initial max pooling, 256-example batches and six epochs at 0.002 without selection. Clean gap is training accuracy on unaugmented inputs minus test accuracy. Training times include scheduled validation and exclude final testing and curvature diagnostics. Power iteration returns a signed dominant Rayleigh estimate, not a certified maximum. Six Hutchinson probes estimate trace on the first 256 validation examples. Neither changes training.
- **Inference.** Results in `seeds`, `summary` and `paired` are available as CSV and JSON. Success means target reached when a target exists and completion without divergence otherwise. Capped step summaries assign the horizon on divergence. Loss and accuracy summaries condition on nondivergence. Equal-time accuracy uses the latest complete validation epoch available by the shorter paired training duration, with no interpolation or schedule adjustment. Divergences count separately. The log10 summaries floor nonnegative losses at 1e-30. Negative objectives have no log entry. Null endpoints and unavailable metrics stay missing. Pair by seed within task and phase. Differences use the listed arm minus its reference. Report sample SD, median and the mean with a two-sided Student interval at 95%. Exact two-sided sign flips are sensitivity checks under exchangeability. Five pairs cannot give a two-sided exact p below 0.0625. The prespecified primary comparison is held-out CIFAR-10 accuracy. Other comparisons are exploratory. Nominal intervals across the sweep have no simultaneous coverage guarantee. Never pool the same seeds across transformations as independent replications.
