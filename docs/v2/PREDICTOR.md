# Identity-only signed-benefit predictor

## Action and label

For a frozen backbone and one labeled development image, compute FP32 softmax on each view. `a1` is the top class for identity. `a5` is the top class after arithmetic averaging of the five view probabilities. All class ties go to the lowest class index. Use identity, horizontal flip, and two-pixel content shifts left, right and up with reflection padding excluding the edge pixel. Transform before normalization. Denote the corresponding correctness indicators by `C1` and `C5`. The label is `Y = C5 − C1`.

| Identity | Five-view bundle | Label |
| --- | --- | ---: |
| Incorrect | Correct | +1 |
| Correct | Incorrect | −1 |
| Correct | Correct | 0 |
| Incorrect | Incorrect | 0 |

A class change with unchanged correctness is zero. All labels are generated on development data before inference. A label and a cache are necessary for training targets. At decision time the predictor only receives identity features and cannot see any computed or cached extra views, model logits from other images, raw pixels, upstream embeddings, condition/severity, labels, or image ID as a feature. IDs serve only to break ranking ties. `a5` denotes one fixed treatment at every budget and cannot select its own transform set.

## Features and model

Fit one unweighted L2-regularized multinomial logistic model per checkpoint. Use natural-log entropy (with `0 log 0 = 0`), top softmax probability, top-two probability margin, and fixed predicted-class indicators for classes 0–8 (reference class 9). This is 12 inputs, plus an intercept for each non-reference outcome. The discriminative features describe concentration, decision ambiguity and class-specific augmentation behavior using the same first prediction. The primary feature set is closed. Full probability vectors, extra statistics, interactions and neural predictors would require a new protocol.

Compute the continuous features from the stored FP32 identity probability vector using float64 arithmetic, with `p=0` terms omitted in entropy. Standardize the three continuous features with fit-only means and population SDs, using scale one for a constant feature. Leave indicators as 0/1. For the neutral reference outcome fix the logit at zero. Fit by minimizing mean multinomial negative log likelihood plus `(lambda/2) * sum(nonbias coefficient^2)`. Retain true outcome prevalences by omitting class reweighting or resampling. Set an unpenalized intercept for each of the two modeled outcome logits. Save learned probabilities and the score

`s(x) = P(Y=+1 | identity features) − P(Y=−1 | identity features)`.

For any chunk with `K` equal-cost upgrades, expected correct predictions conditional on the chunk's identity information equal the expected identity total plus the sum of expected signed gains of selected inputs. The largest `K` true conditional gains maximize that sum by exchange, without needing independent outcomes. The fitted score approximates conditioning on each image's identity features, under the assumption that the rest of the chunk brings no additional predictive information beyond those features. This argument is limited to the fixed 1-versus-5 action and cardinality quota. Predictors can misrank under shift. The exact-budget rule fills its quota even when the marginal predicted gain is negative, so it can lose to spending less in a deployment with a budget ceiling.

## ID-disjoint development and exact selection

1. Within each class of the backbone's 5,000 held-out IDs, sort by ascending raw bytes of `SHA-256(ASCII("aie332-v2-predictor-split-v1:" + five-digit zero-padded training ID))`, then ascending ID for digest ties. First 350/class fit, remaining 150/class validate. This yields 3,500 fit and 1,500 validation IDs shared across checkpoints. Deterministically reproduce the V1 four-group Gaussian/shot assignment over the full held-out pool first. Each ID gives one clean and one V1-recipe noisy row. Both rows stay on the same side. There are 7,000 fit and 3,000 validation pairs of `(features, outcome)` per checkpoint, counting clean and noisy image rows. Neither split contains official test IDs or pixels. [V1 deterministic source recipe](../bootcamp/FINAL_PROTOCOL.md)
2. Freeze all base checkpoints first. Use float64 deterministic full-batch L-BFGS with zero initialization, analytic gradients, a maximum 1,000 iterations, gradient infinity-norm tolerance `1e-8` or relative objective tolerance `1e-12`. Pin the exact solver version and stopping implementation before the pilot. Reject failed or nonfinite fits. Before fitting require at least 20 unique fit IDs carrying each nonzero outcome (IDs may contribute both directions via copies). If any checkpoint fails support or convergence, halt before target inference and review the development design without filling holes with test information.
3. Search `lambda ∈ {0.0001, 0.001, 0.01, 0.1}` on fit IDs. Choose the lowest unweighted multiclass NLL on validation IDs, weighting clean and noisy rows equally. Among candidates within `1e-8` absolute of the minimum choose the largest lambda. Freeze the selected fit-only coefficients and scaler. No refit on validation. Use the same deterministic four-candidate procedure for the entropy-only ablation. Report the candidate grid, fit status, validation NLL, event-level Brier scores and event counts. Event-wise reliability diagrams with fixed probability bins are descriptive. Small counts should remain visible.
4. Use the same score vector at budgets 2, 3 and 4. On the test set, fit, calibrate and choose nothing. Report separately whether the actual benefit among chosen images came from more helpful flips, fewer harmful flips or both. A `P(help)`-only replay uses the exact same frozen full-model probabilities at three passes. That ablation isolates subtraction of harm without adding a fit. Entropy-only signed-benefit ranking tests whether the additional features contribute beyond a learned map of entropy. [Experiment matrix](EXPERIMENT_MATRIX.md)
