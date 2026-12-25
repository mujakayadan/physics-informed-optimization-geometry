# When angular momentum helps and hurts optimization

**Muja Kayadan · Computational research report**

## Decision in brief

Keep AdamW as the practical baseline. Publish this work, if pursued, as a study of angular motion, reference frames and negative results. The evidence supports a conditional benefit for exploration on a known ring of minima. It gives no consistent reason to pay the additional cost of the current orbital optimizer.

Our primary test paired five new CIFAR-10 initializations. The feedback arm changed accuracy by **−0.074 percentage points** (95% Student interval −0.581 to +0.433) and required **2.61 times** as long. A striking synthetic gain depended on one late loss spike. A mechanism control that kept the original direction also avoided it.

Read the [manuscript](manuscript.pdf), [decision memo](decision.md), [protocol](protocol.md), [30-theorem ledger](theory.md), [23-row literature comparison](related.md), [optimizer API](algorithms.md) and [transformer design](language.md). All figures use measured data.

## Question and scope

Can explicitly controlling the angular magnitude of an update separate loss reduction from exploration? The operative distinction is the reference frame. Momentum carries prior displacement forward. AdamW rescales a first moment using coordinatewise second moments. Magnetic steering changes a direction, with exact norm preservation for a Cayley substep. An orbital method additionally needs a point about which motion is measured. Its local tangent plane generally cuts across a loss contour. Finding a useful center remains an assumption.

[Prior work on conserved angular motion in attention](https://arxiv.org/abs/2601.22257) and [radial projection in AdamP](https://arxiv.org/abs/2006.08217) rule out a broad novelty claim. The practical research question concerns the incremental value of feeding back a moving-center area signal. The [literature comparison](related.md) covers invariants, centering, complexity, Adam connections, evidence and open gaps, including the distinction from population search. Semantic Scholar rate-limited the review and Google Scholar required verification. Primary manuscripts, OpenAlex, Crossref, arXiv and pinned implementations supplied the available evidence.

## What the mathematics predicts

Write $M=r\wedge v=rv^T-vr^T$ and $J=\|r\|\|v_\perp\|$. A heavy-ball proposal $u=\beta v-\eta g$ controlled by radial and tangential gains $a,b$ gives the following identity after updating the EMA center with retention $q$ and no weight decay.

$$
M'=qb(\beta M-\eta r\wedge g).
$$

A fixed-center radial force already gives ordinary heavy ball the exact damping law $M'=\beta M$. Following the center multiplies the result by $q$. A controller can therefore change angular magnitude by changing the frame alone. The coupled map $(r',v')=(ar+bv,cr+dv)$ preserves the bivector when $ad-bc=1$. Velocity-only rotation need not preserve it. In a conservative central field, nonzero fixed angular momentum contributes $J^2/(2R^2)$ to the radial effective potential. Under more general dynamics, the bound $J\le R\|v\|$ still rules out reaching the center with a realized angular magnitude bounded away from zero and bounded speed.

The [theory note](theory.md) derives both absolute and relative transport, the continuous and discrete laws, weight-decay torque and the conditional effective potential. The full Lean build checked 87 theorems across six modules. The axiom audit of 117 public theorems and lemmas used only standard foundations. The proofs concern real vectors and specified dynamics. They establish neither convergence of AdamW nor a generalization guarantee.

## Algorithms and validation

The primary algorithm acts on the normalized, bias-corrected Adam direction. It blends the proposed tangent into a bounded gain toward 0.99 times the preceding controlled proposal magnitude, with a maximum gain of 2, using cosine strength from 0.25 to zero. The center tracks the post-step parameters with retention 0.95. Initialize at the first valid proposal. At zero radius, with a scalar block or with no reliable transverse direction, skip angular amplification. Subtracting projections costs linear work and state per block. The [implementation](../../src/orbital.py) uses no dense bivectors or Hessians.

The constant-gain version reduces to rank-one projection plus scalar rescaling. An adaptive target without clipping is equivalent to smoothing the scalar raw area. The EMA radius is a filtered history of actual displacements. These equivalences motivate the length-only, direction-only, speed-only, center-tracking, rotation, clipping and damping controls. Separate arms test pre-scaling, post-scaling, metric coordinates, displacement units, fixed and adaptive targets, projected SGD, radial-plane Cayley and damped Verlet.

All 24 [automated tests](../../tests/test_orbital.py) passed, including CPU/CUDA comparisons, reduced-precision master-state restoration and scheduled zero-strength AdamW. With identical gradients, the CUDA check allows eight machine epsilons over 20 updates. In 100 five-dimensional random checks, the largest moving-center residual was $2.67\times10^{-15}$ in float64 and $1.61\times10^{-6}$ in float32. A stress test exposed cancellation for nearly collinear Cayley inputs. A second projection limited the maximum observed relative norm error to $3.58\times10^{-7}$ in float32. All synthetic records in the analysis use the checked implementation.

## Reproduction

We called the original suite functions directly with the published seeds and horizons. Among 25 sampling runs, 195 deterministic ravine runs and 200 rotated quadratic runs, every non-timing field matched at 1e−14 absolute or 1e−10 relative tolerance. In the 15-epoch CIFAR-10 suite, all 33 divergence flags agreed, including three explicit-rotation failures at 0.55. The [field comparison](../../experiments/optimizers/orbital/results/reproduction.csv) retains all deviations.

For the foliation bridge, the published entry point with 20 CPU threads reproduced all 735 non-timing fields across 105 runs within the same tolerance. Running one seed at a time on one thread changed 47 fields, including the mean out-of-distribution error for the undamped Cholesky BFGS arm (0.01816 versus 0.01700). No divergence flags changed. Thread count and grouping changed together, so this check does not isolate a cause.

| Original CIFAR-10 setting | Archived accuracy | Fresh accuracy |
|---|---:|---:|
| Momentum | 80.80% | 81.21% |
| Gradient-aligned Cayley | 81.08% | 80.81% |
| AdamW | 86.78% | 86.70% |
| Annealed Magnetic-AdamW | 86.92% | 86.83% |
| OrbitalAdamW | — | 86.67% |

The reported step counts use one-based pre-update checks. These accuracies are means across the original three seeds, 15 epochs, all training examples and the official test set called validation in the archived code. The small historical ordering between gradient-aligned Cayley and momentum reversed. The script enables cuDNN benchmarking and TF32 without deterministic algorithms. The same GPU and seeds therefore do not imply identical trajectories. We did not attribute the discrepancy to any single kernel. Historical scores were excluded from model selection.

The six-epoch learning-rate stress tests were less reproducible. We ran each archived seed separately and repeated the sweep in the original order, with all three seeds per setting. The [seed-level comparison](../../experiments/optimizers/orbital/results/stress_orders.csv) records both orders. The two repeats reuse the same seeds. They are sensitivity checks and supply no additional independent samples.

| Stress test | Runs per pass | Archive failures | Seed-first failures | Original-order failures | Disagreements with archive, seed-first / original order |
|---|---:|---:|---:|---:|---:|
| Fashion-MNIST | 120 | 38 | 39 | 38 | 5 / 2 |
| CIFAR-10 | 90 | 9 | 11 | 12 | 6 / 3 |

At 8× learning rate on Fashion-MNIST, clipping failed on archived seed 2, survived every seed-first run and failed on original-order replay seed 0. On CIFAR-10, the original-order run added failures for heavy ball and CSL at 8× and Nesterov at 5×. FLASO finished all three seeds at 8× in both repeats on both tasks. Its CIFAR-10 accuracy at 8× averaged 70.52% in the archive, 70.53% in the seed-first repeat and 70.79% in the original-order repeat. The exact boundary of instability remains uncertain even after restoring the order.

## Why a large synthetic improvement did not transfer

| Original task, n = 5 | AdamW mean steps | Orbital mean steps | Paired difference [95% interval] | Length-only mean steps |
|---|---:|---:|---:|---:|
| Rosenbrock 2D | 1,565.4 | 1,583.4 | +18.0 [−9.6, +45.6] | 1,577.8 |
| Coupled Rosenbrock 10D | 2,104.0 | 2,106.6 | +2.6 [+0.3, +4.9] | 2,104.2 |
| Saddle-ravine 10D | 81.0 | 105.8 | +24.8 [+22.8, +26.8] | 82.8 |

All three methods hit every original target. On the coupled objective, AdamW's mean endpoint was 3.64e−4 versus 6.27e−11 for orbital control. One AdamW seed had a pre-step loss of 1.13e−14 at step 3,422 and finished near 0.00182. AdamW had the smaller loss on **four of five seeds**. The separate medians favored orbital (9.12e−14 versus 3.29e−11). They come from different seeds and need not agree with the paired ranking. The paired log10 difference was −2.14 [−8.29, +4.02]. Keeping the Adam direction and changing just its length achieved 5.28e−11 mean final loss. The result cannot distinguish an angular benefit from a perturbation of the trajectory.

Ten new starts and ±1% rate changes reinforced that caution. The 10D mean loss at the base rate favored orbital 1.66e−4 versus 4.45e−4. At 99% of base it favored AdamW 0.00359 versus 0.00669. Length-only had the lowest mean of the four arms at each tested rate. On saddle-ravine the primary arm was below threshold on 50.1% of the last 100 checks against AdamW's 78.1%. Escape times differed by only +0.4 steps [−0.28, +1.08]. After equal-budget tuning the mean 10D first-hit count was 1,503 for AdamW and 1,853.4 for orbital.

A full-strength capped target missed all five 2D targets, with a finite mean endpoint of 5.17e7. The published divergence cutoff is 1e12. A low divergence count can conceal severe practical failure.

## A stronger heavy-ball control

Five paired held-out starts on the untransformed coupled objective all favored angular heavy ball in steps. Twenty further pairs gave the following results. A miss or divergence costs the full 3,500-step cap.

| Method | Hits / 20 | Diverged | Mean steps | Median | Paired mean difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| Heavy ball | 17 | 1 | 1,198.55 | 797.0 | Reference |
| Rate +5% | 19 | 0 | 904.20 | 762.5 | −294 [−672, +83] |
| Angular | 19 | 1 | 915.25 | 782.5 | −283 [−671, +104] |
| Length only | 20 | 0 | 813.80 | 806.5 | −385 [−840, +70] |
| Tangent speed only | 19 | 1 | 933.15 | 800.0 | −265 [−647, +117] |
| Gradient-aligned Cayley | 18 | 1 | 1,037.75 | 772.0 | −161 [−665, +343] |

A higher learning rate was faster on 19 pairs and tied on one. Only that contrast survived the five-comparison Holm correction on exact sign flips (adjusted p = 0.000019, angular p = 0.078). The wide Student intervals reflect skew from capped misses. Length-only wins by mean while a rate increase wins by median. The apparent improvement depends on how one values expensive failures.

## Where exploration is real

![Measured ring experiment](figures/fig8-ring.png)

With a known symmetry center and no initial transverse impulse, all 50 radial starts retained zero angular motion. On ten paired radii with an initial tangent speed of 0.01, ordinary damping covered 0.0004 radians while remaining below the loss threshold. Fixed feedback covered 5.47, cosine blending 4.20 and a constant tangent multiplier 5.74. The fixed target initializes after the first damped kick and retains 95% of the initial angular magnitude. The multiplier retains 100%. The fixed rule finished at mean loss 1.30e−5, while annealing finished at 1.69e−11. Under a radial force, multiplying tangent velocity by the reciprocal damping factor exactly cancels its contraction. This simple explanation limits the optimizer claim while preserving the positive exploration result.

Additional diagnostics cover 20 tasks at dimensions from 2 to 1,000. Both heavy-ball arms diverged in all five diagnostic runs at condition 10,000 and on the rescaled Rosenbrock objective. No other diagnostic arms diverged. The fixed-origin orbital median changed from 8.10e−7 to 5.61e−8 after translating the coupled objective. With an EMA it stayed close to 6e−8. Rotation raised the latter median to 1.32e−4 and rescaling to 8.89e−3. Permutations and ReLU layer rescalings were also checked numerically. Euclidean angular momentum is coordinate-dependent, and the diagonal metric changes across iterations.

## Neural comparison

Each of the following comparisons uses five independent paired seeds. Accuracy is in percentage points, and the language metric is nats per character, for which lower is better. The interval is for the paired change, orbital minus AdamW. Times are means in seconds, with identical work budgets within a task.

| Task | AdamW | Orbital | Change [95% interval] | Seconds, AdamW / orbital |
|---|---:|---:|---:|---:|
| CIFAR-10, ResNet-9 | 86.312 | 86.238 | −0.074 [−0.581, +0.433] | 18.68 / 48.69 |
| Fashion-MNIST, ConvNet | 80.038 | 80.132 | +0.094 [−0.142, +0.330] | 2.58 / 6.42 |
| CIFAR-100, ResNet-18 | 52.174 | 52.256 | +0.082 [−0.362, +0.526] | 30.18 / 66.00 |
| Tiny Shakespeare, causal transformer | 2.420810 | 2.420859 | +0.000049 [−0.000111, +0.000209] | 0.97 / 4.41 |
| Sentiment, transformer | 73.221 | 73.154 | −0.067 [−0.416, +0.282] | 0.83 / 4.03 |

The primary CIFAR-10 changes for indices 20–24 were −0.66, −0.02, +0.24, −0.28 and +0.35 points. Mean paired change −0.074, median −0.02, sample SD 0.408 and exact sign-flip p = 0.6875. No CIFAR-10 pair diverged. Training and scheduled validation cost an extra 30.01 seconds [27.91, 32.12]. By the time AdamW completed 15 epochs, the orbital arm had completed five in each pair. Its validation accuracy at the latest available checkpoint averaged 77.31%, versus 87.01% for AdamW. This is a time-truncated comparison with the original schedules. It cannot predict performance with a separately optimized shorter schedule.

On CIFAR-10, throughput fell from 36,141 to 13,876 examples/s. Optimizer state rose from 2.00 to 3.00 MiB. The clean generalization gap changed by +0.057 points [−0.430, +0.544], and the signed dominant Hessian estimate by −8.0 [−82.2, +66.1]. Neither supports a clear regularization advantage. In the [isolated CUDA profile](algorithms.md), splitting one million coordinates into eight blocks raised the angular step from 1.306 to 10.485 ms. Eager tensor dispatch is expensive even when the asymptotic work is linear. The [raw profile](../../experiments/optimizers/orbital/results/profile_steps.json) records CUDA event, enqueue and synchronized wall timings separately.

In the two-seed Fashion validation screen, AdamW achieved 76.54%, feedback 76.68%, displacement units 76.65%, pre-scaling 76.71%, metric control 76.63%, matched length 76.78% and direction-only control 76.83%. Zero strength achieved 76.75%. Small differences remain even with correction disabled in end-to-end training. The optimizer identity test supplies identical gradients, while these runs allow different floating-point paths and accumulate subsequent gradient differences. No placement earned a promotion on this evidence.

The architecture and dataset transfers are deliberately limited in duration. The character model and classifier used one 64-wide transformer block. The [data note](language.md) identifies the sources, hashes, attribution, split sizes and sequence construction. We draw no scaling conclusions from these tasks.

## Limits and next experiments

The primary criterion was a +0.5-point accuracy improvement, subject to cost. The nominal paired interval lies below that threshold. The lower bound permits harm, and five paired runs do not establish equivalence. The nominal intervals in the broad sweep are descriptive, with correlated transformations, selection bias and no simultaneous coverage guarantee. The transformer and larger-image tests are short, with fixed splits. Fast eager kernels, hardware load and ordering can change absolute timing. Hessian estimates depend on the probe subset. We make no claims about asymptotic performance or the supply of natural symmetries in other networks.

A useful next study would start with a known network symmetry, measure motion along its actual orbit, and isolate how much of that motion affects predictions. Compare fixed tangent gain, projection and a fused scalar filter under equal time, with an independent dataset and a predeclared practical threshold. The current evidence does not justify paid scaling.

## Reproduction and raw evidence

The data contain 3,113 observations, including 315 replays and 768 seed-by-seed replications. These counts include reused seeds, diagnostic trajectories and failed configurations. A separate microbenchmark contains 40 GPU trials. Across 240 device-wide samples from the RTX 5070, utilization had a median of 83% and a maximum of 99%. Peak sampled temperature was 71°C and peak sampled device memory use was 5,631 MiB. These samples also include desktop workloads.

The [protocol](protocol.md) gives commands, setup, all seed roles, failure accounting and the recovery procedure. The [per-seed CSV](../../experiments/optimizers/orbital/results/seeds.csv), [aggregate CSV](../../experiments/optimizers/orbital/results/summary.csv), [paired CSV](../../experiments/optimizers/orbital/results/paired.csv) and [Holm checks](../../experiments/optimizers/orbital/results/ravine_holm.json) retain the numbers behind the comparisons. Matching JSON files and detailed per-run traces sit beside them. Consult the [research log](log.md) for the protocol lock and follow-up decisions.
