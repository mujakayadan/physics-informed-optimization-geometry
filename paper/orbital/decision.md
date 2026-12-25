# Decision memo · Orbital optimization

**Recommendation** — Prepare a theory and negative-results paper. Retain ordinary AdamW for general training. Keep the orbital implementation available for controlled experiments. No paid compute is warranted by the present results.

## Evidence behind the decision

| Decision question | Finding | Consequence |
|---|---|---|
| Does the primary method clear the practical threshold? | CIFAR-10 changed by −0.074 points across five pairs. Its 95% paired Student interval ends at +0.433, below the prespecified +0.5 threshold. | Do not promote it as a general replacement. The small sample does not establish equivalence. |
| Does training cost improve? | Matched epochs required 48.69 versus 18.68 seconds. The latest complete epoch at the shorter budget gave 77.31% versus 87.01% validation accuracy. | Dispatch cost matters even though the state and work scale linearly. |
| Is there a specific exploration effect? | On a known ring, fixed feedback sustained 5.47 low-loss radians after an impulse. A constant multiplier sustained 5.74. Both stayed radial without the impulse. | The mechanism is real under a central-force assumption. The extra state is unnecessary in that case. |
| Does the strongest synthetic result isolate angular feedback? | A single late AdamW spike dominated the 10D mean. A length-only control avoided it. Raising the heavy-ball rate by 5% was faster than baseline in 19 of 20 additional runs. | Treat endpoint loss, hitting time and stability as separate outcomes. |
| Does the evidence transfer? | Fashion-MNIST, CIFAR-100 and both transformer comparisons had paired intervals spanning zero. All five workloads cost more with the present implementation. | Retain the findings as short-horizon, implementation-specific evidence. |

## Suitable contribution

Lead with the fixed and moving-center transport laws, the failure of speed preservation to imply angular conservation, and the distinction between scalar budget and realized motion. Pair each with measured examples, including the failed hard constraint. The [prior-art comparison](related.md) identifies existing projection, angular obstruction, symmetry and rotational optimization results. Avoid claims of priority or global convergence.

## Evidence that would change the recommendation

Reconsider practical adoption if an independently implemented, fused controller beats a tuned simple gain and AdamW at equal wall time on a predeclared workload, with a replicated practical effect. A theoretical continuation should identify a loss symmetry before choosing a center, distinguish angular travel from function change and test the same control under equivalent parameterizations.

The [manuscript](manuscript.pdf) reports all comparisons, including negative results.
