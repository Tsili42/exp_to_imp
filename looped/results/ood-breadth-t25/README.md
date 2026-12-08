# Does broader training transfer to held-out symbol biases?

Matched left-removal runs on C3 and C5, length 25, one block used 4 times. Broader training keeps 80% of sequences uniform in expectation and samples 10% each from iid Binomial(n−1, .35) or Binomial(n−1, .65), with one component per sequence. None of the four fixed test probabilities is a training component.

## Final greedy accuracy

Each entry below is a percentage on 4,096 sequences per test law; each model received 50,000 updates. Primary metric: **strict direct answer**, the first two generated tokens must be the correct q₂₅ and EOS. [final.csv](final.csv) also includes exact hit counts, the paper metric (correct state immediately before first EOS), first-token accuracy, EOS rate and mean emitted length. No seeds are filtered.

Paper and strict accuracy differ in 1/60 run × law cells (largest absolute gap 0.05 points).

**C3, broad minus uniform** (points; seeds 42 / 43 / 44): clean **+0.0 / +0.1 / +65.9**; mean of the two extreme held-out laws (.2, .8) **+0.0 / +13.7 / +61.1**. The mean weights both shift directions equally; see each direction below.

**C5, broad minus uniform** (points; seeds 42 / 43 / 44): clean **-0.1 / +0.5 / -0.3**; mean of the two extreme held-out laws (.2, .8) **-0.1 / +0.0 / -0.3**. The mean weights both shift directions equally; see each direction below.

Among the 1 matched counter/seed pairs with both training arms above 95% on clean, broad training improved the mean of the two extreme laws in 1/1 (change range +13.67 to +13.67 points).

Among the 5 matched counter/seed pairs with at least one arm at or below 95% on clean, broad training improved the mean of the two extreme laws in 3/5 (change range -0.33 to +61.15 points).

| Counter | Training | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 42 | 32.76 | 33.33 | 31.74 | 34.13 | 33.74 |
| C3 | uniform | 43 | 99.71 | 69.38 | 97.68 | 98.29 | 89.09 |
| C3 | uniform | 44 | 33.42 | 33.30 | 33.25 | 32.79 | 33.13 |
| C3 | broad | 42 | 32.76 | 33.33 | 31.74 | 34.11 | 33.79 |
| C3 | broad | 43 | 99.78 | 99.49 | 98.05 | 99.27 | 86.33 |
| C3 | broad | 44 | 99.37 | 95.97 | 98.36 | 98.85 | 92.75 |
| C5 | uniform | 42 | 20.58 | 20.24 | 20.61 | 20.90 | 19.85 |
| C5 | uniform | 43 | 19.14 | 20.04 | 20.34 | 18.95 | 20.48 |
| C5 | uniform | 44 | 20.95 | 19.90 | 19.63 | 20.56 | 19.82 |
| C5 | broad | 42 | 20.46 | 19.82 | 20.90 | 20.95 | 20.14 |
| C5 | broad | 43 | 19.68 | 20.56 | 18.02 | 19.48 | 20.04 |
| C5 | broad | 44 | 20.68 | 19.29 | 19.65 | 20.12 | 19.78 |

**Seeds strictly above 95% direct-answer accuracy**, out of three, separately for each test law. The uniform column measures clean success; the others test held-out shifts.

| Counter | Training | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 1 | 0 | 1 | 1 | 0 |
| C3 | broad | 2 | 2 | 2 | 2 | 0 |
| C5 | uniform | 0 | 0 | 0 | 0 | 0 |
| C5 | broad | 0 | 0 | 0 | 0 | 0 |

**Matched changes** (broad minus uniform, percentage points). A run failing the clean threshold remains in all comparisons.

| Counter | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | 42 | +0.00 | +0.00 | +0.00 | -0.02 | +0.05 |
| C3 | 43 | +0.07 | +30.10 | +0.37 | +0.98 | -2.76 |
| C3 | 44 | +65.94 | +62.67 | +65.11 | +66.06 | +59.62 |
| C5 | 42 | -0.12 | -0.42 | +0.29 | +0.05 | +0.29 |
| C5 | 43 | +0.54 | +0.51 | -2.32 | +0.54 | -0.44 |
| C5 | 44 | -0.27 | -0.61 | +0.02 | -0.44 | -0.05 |

## Does distance from the uniform prefix distribution explain the stage trend?

The target at stage k is qₖ, not q₂₅. With fixed prefix p, the expected raw-sum shift in uniform standard deviations grows as √k. Two controls use uniform suffixes: **fixed sum** samples uniform prefixes conditional on exact sums chosen near target z, balanced over residues (nearest feasible sum for each residue); **fixed drift** changes binomial pₖ with k to hold the expected z constant, not the realized sum, variance or residue composition. Thus even equal target z does not match the full test laws.

Below: change in first-state accuracy (points) from k=8 to k=24 for the positive shift, each triplet in seed order 42 / 43 / 44. These fixed stages avoid empty suffixes. Full trajectories for both signs distinguish shared trends from seed-specific failures.

| Counter | Training | Uniform | p=.8 prefix | Sum z=+2 | Mean drift z=+2 |
| --- | --- | --- | --- | --- | --- |
| C3 | uniform | +0.3 / -0.5 / -2.5 | +3.7 / -13.1 / -1.1 | -2.7 / -0.2 / -0.7 | +0.3 / -1.9 / +1.9 |
| C3 | broad | -66.5 / -0.5 / -0.3 | -61.7 / -3.8 / -11.2 | -66.7 / -1.1 / -2.8 | -63.9 / -0.7 / -2.1 |
| C5 | uniform | -79.0 / +0.3 / -80.7 | -72.3 / -0.7 / -76.5 | -78.0 / +0.1 / -79.7 | -75.0 / +0.8 / -80.5 |
| C5 | broad | -79.3 / -80.5 / -79.5 | -75.5 / -76.2 / -74.9 | -78.8 / -77.5 / -79.2 | -80.6 / -81.1 / -80.2 |

Across both directions, fixed-p prefix accuracy fell by more than 5 points from k=8 to 24 in 15/24 run × direction comparisons. Among those 15, the same-size decline was absent in 3 with conditioned sums near z=±2 and in 2 with matched expected drift. The 5-point cutoff is descriptive, not a significance test.

Distance plots: [C3, p=0.2](distance-c3-p2.svg) · [C3, p=0.8](distance-c3-p8.svg) · [C5, p=0.2](distance-c5-p2.svg) · [C5, p=0.8](distance-c5-p8.svg).

## Can changing a label-irrelevant suffix change the prediction?

The prefix-only and both-region perturbations can change the correct class. Only suffix-only keeps the identical prefix and label: a paired token flip there demonstrates dependence on this suffix intervention, whereas an accuracy difference can hide offsetting errors and repairs. A low flip rate in an inaccurate run may also reflect a near-constant predictor. k=25 has no suffix; it is excluded from this comparison.

At the midpoint (k=13, p=.8), each triplet gives the three seeds (42 / 43 / 44), in percent. The regional plots give **both** accuracy and paired flips for all perturbations and intermediate stages, at p=.2 and .8.

| Counter | Training | Uniform acc. | Prefix acc. | Suffix acc. | Both acc. | Suffix flips |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 34.4 / 99.8 / 32.9 | 34.2 / 91.9 / 32.4 | 34.4 / 99.8 / 33.0 | 34.2 / 92.3 / 32.1 | 0.0 / 0.2 / 0.1 |
| C3 | broad | 99.9 / 99.9 / 99.6 | 91.9 / 97.2 / 99.9 | 99.8 / 99.8 / 96.8 | 91.7 / 97.8 / 95.1 | 0.1 / 0.3 / 3.0 |
| C5 | uniform | 20.5 / 20.7 / 99.9 | 21.1 / 21.8 / 94.1 | 20.5 / 18.7 / 99.9 | 21.1 / 20.0 / 92.6 | 0.0 / 39.0 / 0.2 |
| C5 | broad | 99.9 / 99.9 / 99.2 | 96.2 / 95.9 / 94.2 | 99.8 / 99.9 / 94.8 | 95.9 / 96.2 / 89.6 | 0.1 / 0.0 / 4.9 |

At k=13, p=0.2 suffix replacements flipped at least one prediction in 9/12 runs (range 0.0–33.6% of prompts). The paired net accuracy loss ranged from -0.2 to +1.0 points; positive means more correct-to-wrong than wrong-to-correct.

At k=13, p=0.8 suffix replacements flipped at least one prediction in 9/12 runs (range 0.0–39.0% of prompts). The paired net accuracy loss ranged from -0.1 to +4.4 points; positive means more correct-to-wrong than wrong-to-correct.

Regional plots: [C3, p=0.2](region-c3-p2.svg) · [C3, p=0.8](region-c3-p8.svg) · [C5, p=0.2](region-c5-p2.svg) · [C5, p=0.8](region-c5-p8.svg).

## Reading and rebuilding the data

[diagnostic.csv](diagnostic.csv) contains all 4,800 stage conditions, 1,024 prompts per supported condition. `hits/total` scores the first token against qₖ. Unsupported z has `total=0`, blank accuracy, and a skip reason. Per-residue JSON lists are indexed by residue starting at 0. `mean_realized_z` standardizes the observed mean raw sum using the uniform k-symbol mean and SD; it is not a per-prompt match. `correct_to_wrong` and `wrong_to_correct` are paired counts under each condition’s own label. Prediction flips compare token IDs, not correctness.

From the repository root, run `python -m looped.report_ood RUN_ROOT OUTPUT_DIR`. Input is one complete log per run, either top-level `*.jsonl` files or nested `metrics.jsonl`. Smoke paths and seed 88 are ignored. Errors on missing or duplicate run/condition/step prevent partial grids from being reported as complete.

Shared test draws make arm comparisons matched, but the three training seeds per counter are the replication units. Stage comparisons involve different checkpoints, target lengths, and input laws; these behavioral probes alone do not establish an internal algorithm or isolate a cause of failure.

### Relation to the earlier pilot

These are **fresh, paired training runs**, not post-hoc evaluations of the original four-pass checkpoints. In the [earlier pilot](../pilot/README.md), uniform-training direct accuracy exceeded 95% in two of three seeds for both C3 and C5; in these reruns it did so in one of three for C3 and none for C5. For example, the C5 seed-42 controls have identical first-update CE (2.49846) but different first-500-update window means (0.88257 vs 0.76148), **before the first end-of-stage diagnostic**. The trainer did not enforce deterministic PyTorch kernels, and the cause of divergence is unverified. Treat the earlier pilot as additional evidence of variability, not as matched intervention controls. Training revision: `2a0d0ef3548a36df9c9106a3d4a54ab1a25190e5`.
