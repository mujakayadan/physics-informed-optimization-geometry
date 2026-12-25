# Cross-minibatch steering study

Frozen training design. Use five new paired seeds 12100–12104 on CIFAR-10 ResNet-9 and the ReLU classifier variant of Fashion-MNIST. CIFAR-10 final test accuracy of guide minus AdamW is primary. Examine guide versus average, shrink and mirror separately. Use paired Student intervals and exact sign flips, with no equivalence inference from five seeds. Report all failures. No test-dependent adjustment.

Each training permutation provides ordinary minibatches A of up to 512. A reference B of 128 examples comes from half a permutation away with wraparound. It excludes the current A but may occur in previous or future updates. All extra-gradient arms run B in training mode without updating persistent batch normalization statistics. Average uses 80% A and 20% B gradient. Guide, mirror and shrink use only A in AdamW's moments. At the same interface as the symmetry study, steer each channel's residual toward the normalized negative projection of B's gradient, retaining the other components. Blend starts at 0.15 and follows cosine decay to zero. Mirror reverses the turn about the existing residual direction. Shrink keeps only its new length. AdamW uses A alone. Arm order rotates per seed.

Use the fixed seed-9103 10% training holdout, no hyperparameter search, prior cosine rates and durations. Probe a separate 256-example validation batch on the first step per epoch in evaluation mode at the uncorrected and corrected weights for guide only. Its scores never affect updates, stopping or schedules. Report probe time separately. The final test set is for scoring alone.

## Follow-up lock

The five Fashion seeds showed a 0.800-point mean advantage of gradient averaging over guidance. Before any replication, fix ten additional seed pairs 12200–12209, running the existing guide, AdamW and average configurations without changes. The primary follow-up endpoint is guide minus average final accuracy. Report the two sets separately. This is a new-seed check on the same examples. Probe gains are clustered by seed. Do not treat individual epochs as independent observations.
