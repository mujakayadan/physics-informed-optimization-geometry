# Temporal agreement experiment

Run from the repository root with the study CUDA environment.

```
python experiments/optimizers/temporal/benchmark_temporal.py
python experiments/optimizers/temporal/analyze.py
```

Ten paired seeds 13000 through 13009 on Fashion-MNIST (6 epochs) and CIFAR-10 (15 epochs). Retain the residual study networks, data, 9103 split and rates. Run all seeds, no tuning, no early selection. Primary endpoint is final CIFAR-10 test accuracy in paired percentage points against both AdamW and 80/20 A/B gradient averaging. Require positive lower two-sided 95% paired t limits against both for evidence of superiority. Report sign-flip sensitivity and all differences. Secondary outcomes include Fashion, test loss, wall time, first-order error and validation probes. Uncertainty is over seeds on fixed splits.

A is the main batch (up to 512). B uses 128 disjoint training rows. Only averaging updates optimizer moments with B. For each channel project current B gradient and its past EMA (decay 0.9, zero initial, update after decision) off the scale and A-gradient span. Multiply positive cosine by a half-cosine envelope from 0.15 to zero. Invalid targets give zero. Compare fixed envelope and a training-only offline control replaying adaptive mean coefficient per channel per epoch, subject to the same validity mask. Replay matches coefficient budgets, not update lengths. Rotate order with adaptive preceding replay. Probe each steering arm once per epoch on validation at the first step, comparing the selected and unmodified AdamW proposal from the same state. Test only at final epoch per run.

## Exploratory continuation diagnostic

Run `python experiments/optimizers/temporal/continuation.py` separately. Use fresh seeds 13100 through 13109 on each training split. After 20 adaptive steps, duplicate the network, buffers and AdamW state just before applying correction 21. Apply that correction to only one branch. Feed both the same augmented examples and use plain AdamW for up to 50 more updates, still within epoch one. Record full validation cross-entropy at lags 0, 1, 5, 20 and 50. Use deterministic CUDA algorithms, BF16 training and TF32 disabled. This diagnostic isolates the downstream effect of one intervention and never accesses the test split.

At each of the first 21 base proposals, use the first 512 validation rows in evaluation mode to measure the local full-strength benefit. Compute the sum of centered coefficient times centered benefit within each channel, verifying equality to adaptive minus time-constant predicted benefit on these identical states. The probe gradients are discarded. The optimizer never receives a validation gradient.

For deterministic CIFAR backpropagation the diagnostic computes global max pooling via a flattened spatial maximum with first-index tie handling. Main runs use the original adaptive max pool.
