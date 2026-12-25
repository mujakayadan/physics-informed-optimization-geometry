# Short-horizon residual selection

Train the two temporal-study classifiers on the same seed-9103 partitions with ten new seeds 14000–14009 each. Rotate four arms serially. Primary comparisons use final CIFAR-10 accuracy with paired 95% t intervals against both AdamW and 80/20 gradient averaging. Require both lower limits above zero for superiority. Also report sign-flip sensitivity, loss, cost, immediate control, and Fashion-MNIST. No checkpoint selection, retuning or early stopping. Same update counts, unequal compute. Use deterministic CUDA, global spatial maximum and BF16 training.

At zero-based epoch indices 4, 20, 36 and so on with at least 12 subsequent steps, propose the temporal study's fixed cosine-cap correction using B (128 rows offset by half the shuffled epoch). A is the main batch of up to 512. Compare the two decisions with the same training-only C (512 rows offset by one third), disjoint from A, B and the next 12 A batches. The immediate arm accepts if C loss drops at once. Lookahead accepts if it drops after three actual upcoming A updates on copies of both states, including moments and buffers. Score in evaluation mode. Future augmentation uses a cloned generator. Only the selected current parameters are committed. Averaging uses B on every update. Rows may recur across time.

For lookahead, audit both branches at indices 4 and 52 every epoch. Measure held-out loss differences at lags 3 and 12 on fixed validation slices of 1024 each, after the decision. Compare sign accuracy with the same-state immediate prediction and always accepting or rejecting. Positive means strict improvement. Report realized gain for predicted positives and mean policy gain including zero for abstention. Use seed-level means for intervals. Lag 3 is the primary prediction endpoint and lag 12 tests persistence. Require positive lower 95% limits for accuracy differences against immediate and both constant classifiers to claim incremental predictive accuracy. The validation diagnostic never affects selection.

Run from the root in the study environment with an empty results directory for fresh training.

```
python experiments/optimizers/continuation/benchmark_future.py
python experiments/optimizers/continuation/analyze.py
```
