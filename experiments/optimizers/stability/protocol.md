# Residual stability

Run from the repository root using the continuation study CUDA environment and data.

```
python experiments/optimizers/stability/benchmark_stability.py
python experiments/optimizers/stability/analyze.py
```

Paired seeds 15000 through 15009. Same deterministic training setup, tasks, split, rates and interfaces as the continuation study. No tuning or early selection. Four rotating arms use equal live updates with unequal compute. AdamW uses A, averaging uses 80% A and 20% B each update. At zero-based indices 4 and 48 of each epoch, both steering arms consider either sign of a projected pairwise skew rotation of the AdamW residual. Cayley cap 0.15 decays by a half cosine. Per-channel lapse is 1/sqrt(1+(norm B gradient/norm A gradient)^2), with degenerate rows skipped. A has up to 512 examples. Training B takes 128 rows half an epoch away. C takes 512 one third away, disjoint from B, A and the next 24 main batches.

Short selects the largest positive training C gain at lag 3. Stable selects the largest positive minimum across 3 and 12. Ties favor baseline then positive. Duplicate states see identical upcoming batches and augmentations. Live training keeps only the current choice. Validation slices of 1024 per index are read on branch copies only and never used to choose. Evaluate at 3, 12 and 24 on the stable trajectory including counterfactual short selection on the same states. A nonpositive gain counts as a miss. Abstaining has zero gain and counts as no persistent selection.

Primary CIFAR-10 persistence metric is fraction of all decisions selecting a correction that helps validation strictly at all three lags. Compare stable to short and uniform random sign (expected rate). Also report conditional precision, coverage, joint gain at 3 and 12, lag 24 loss reduction and worst gain. Require lower 95% paired t limits above zero against both controls for a positive persistence claim. Separately require positive lower limits for final CIFAR-10 accuracy against both AdamW and averaging for superiority. Seed is the unit. Other results including Fashion-MNIST are descriptive. Use exact sign flips for sensitivity. No isolated effect is attributed to either the skew operator or the lapse.
