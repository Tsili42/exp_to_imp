# Does broader training transfer to held-out symbol biases?

Matched left-removal runs on C3 and C5, length 25, one block used 25 times. Broader training keeps 80% of sequences uniform in expectation and samples 10% each from iid Binomial(n−1, .35) or Binomial(n−1, .65), with one component per sequence. None of the four fixed test probabilities is a training component.

## Final greedy accuracy

Each entry below is a percentage on 4,096 sequences per test law; each model received 50,000 updates. Primary metric: **strict direct answer**, the first two generated tokens must be the correct q₂₅ and EOS. [final.csv](final.csv) also includes exact hit counts, the paper metric (correct state immediately before first EOS), first-token accuracy, EOS rate and mean emitted length. No seeds are filtered.

Paper and strict accuracy differ in 0/60 run × law cells (largest absolute gap 0.00 points).

**C3, broad minus uniform** (points; seeds 42 / 43 / 44): clean **+0.3 / +1.0 / -65.5**; mean of the two extreme held-out laws (.2, .8) **+24.7 / -0.3 / -40.4**. The mean weights both shift directions equally; see each direction below.

**C5, broad minus uniform** (points; seeds 42 / 43 / 44): clean **-0.9 / -1.2 / +1.5**; mean of the two extreme held-out laws (.2, .8) **+0.0 / +0.5 / -0.7**. The mean weights both shift directions equally; see each direction below.

Among the 1 matched counter/seed pairs with both training arms above 95% on clean, broad training improved the mean of the two extreme laws in 1/1 (change range +24.66 to +24.66 points).

Among the 5 matched counter/seed pairs with at least one arm at or below 95% on clean, broad training improved the mean of the two extreme laws in 1/5 (change range -40.42 to +0.54 points).

| Counter | Training | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 42 | 99.37 | 68.12 | 97.29 | 97.24 | 78.78 |
| C3 | uniform | 43 | 32.76 | 33.33 | 31.74 | 34.13 | 33.74 |
| C3 | uniform | 44 | 99.29 | 81.40 | 98.39 | 97.51 | 65.94 |
| C3 | broad | 42 | 99.68 | 98.17 | 99.73 | 99.54 | 98.05 |
| C3 | broad | 43 | 33.81 | 33.37 | 35.01 | 33.08 | 33.13 |
| C3 | broad | 44 | 33.81 | 33.37 | 35.01 | 33.08 | 33.13 |
| C5 | uniform | 42 | 20.46 | 19.82 | 20.90 | 20.95 | 20.14 |
| C5 | uniform | 43 | 20.87 | 19.73 | 19.58 | 20.17 | 19.80 |
| C5 | uniform | 44 | 19.14 | 20.04 | 20.34 | 18.95 | 20.48 |
| C5 | broad | 42 | 19.56 | 19.68 | 21.19 | 18.85 | 20.29 |
| C5 | broad | 43 | 19.68 | 20.56 | 18.02 | 19.48 | 20.04 |
| C5 | broad | 44 | 20.68 | 19.29 | 19.65 | 20.12 | 19.78 |

**Seeds strictly above 95% direct-answer accuracy**, out of three, separately for each test law. The uniform column measures clean success; the others test held-out shifts.

| Counter | Training | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 2 | 0 | 2 | 2 | 0 |
| C3 | broad | 1 | 1 | 1 | 1 | 1 |
| C5 | uniform | 0 | 0 | 0 | 0 | 0 |
| C5 | broad | 0 | 0 | 0 | 0 | 0 |

**Matched changes** (broad minus uniform, percentage points). A run failing the clean threshold remains in all comparisons.

| Counter | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | 42 | +0.32 | +30.05 | +2.44 | +2.29 | +19.26 |
| C3 | 43 | +1.05 | +0.05 | +3.27 | -1.05 | -0.61 |
| C3 | 44 | -65.48 | -48.02 | -63.38 | -64.43 | -32.81 |
| C5 | 42 | -0.90 | -0.15 | +0.29 | -2.10 | +0.15 |
| C5 | 43 | -1.20 | +0.83 | -1.56 | -0.68 | +0.24 |
| C5 | 44 | +1.54 | -0.76 | -0.68 | +1.17 | -0.71 |

## Does distance from the uniform prefix distribution explain the stage trend?

The target at stage k is qₖ, not q₂₅. With fixed prefix p, the expected raw-sum shift in uniform standard deviations grows as √k. Two controls use uniform suffixes: **fixed sum** samples uniform prefixes conditional on exact sums chosen near target z, balanced over residues (nearest feasible sum for each residue); **fixed drift** changes binomial pₖ with k to hold the expected z constant, not the realized sum, variance or residue composition. Thus even equal target z does not match the full test laws.

Below: change in first-state accuracy (points) from k=8 to k=24 for the positive shift, each triplet in seed order 42 / 43 / 44. These fixed stages avoid empty suffixes. Full trajectories for both signs distinguish shared trends from seed-specific failures.

| Counter | Training | Uniform | p=.8 prefix | Sum z=+2 | Mean drift z=+2 |
| --- | --- | --- | --- | --- | --- |
| C3 | uniform | -0.4 / -68.0 / -8.7 | -12.1 / -66.0 / -32.1 | -2.4 / -66.6 / -3.5 | -2.4 / -64.6 / -6.8 |
| C3 | broad | -0.1 / +0.6 / -65.5 | -0.7 / +1.8 / -67.9 | -0.1 / +0.0 / -66.7 | -1.1 / +0.5 / -68.0 |
| C5 | uniform | -77.1 / -81.2 / -79.5 | -52.2 / -64.9 / -78.1 | -63.6 / -73.7 / -80.0 | -62.9 / -72.1 / -81.3 |
| C5 | broad | -2.5 / -81.4 / -80.9 | -57.0 / -79.9 / -77.8 | -5.4 / -79.9 / -80.0 | -1.9 / -79.7 / -83.2 |

Across both directions, fixed-p prefix accuracy fell by more than 5 points from k=8 to 24 in 20/24 run × direction comparisons. Among those 20, the same-size decline was absent in 3 with conditioned sums near z=±2 and in 4 with matched expected drift. The 5-point cutoff is descriptive, not a significance test.

Distance plots: [C3, p=0.2](distance-c3-p2.svg) · [C3, p=0.8](distance-c3-p8.svg) · [C5, p=0.2](distance-c5-p2.svg) · [C5, p=0.8](distance-c5-p8.svg).

## Can changing a label-irrelevant suffix change the prediction?

The prefix-only and both-region perturbations can change the correct class. Only suffix-only keeps the identical prefix and label: a paired token flip there demonstrates dependence on this suffix intervention, whereas an accuracy difference can hide offsetting errors and repairs. A low flip rate in an inaccurate run may also reflect a near-constant predictor. k=25 has no suffix; it is excluded from this comparison.

At the midpoint (k=13, p=.8), each triplet gives the three seeds (42 / 43 / 44), in percent. The regional plots give **both** accuracy and paired flips for all perturbations and intermediate stages, at p=.2 and .8.

| Counter | Training | Uniform acc. | Prefix acc. | Suffix acc. | Both acc. | Suffix flips |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 99.8 / 99.9 / 99.5 | 98.2 / 99.1 / 97.4 | 99.7 / 99.2 / 86.1 | 96.7 / 78.1 / 57.2 | 0.3 / 0.9 / 13.6 |
| C3 | broad | 99.3 / 32.7 / 32.9 | 99.2 / 33.5 / 32.3 | 99.6 / 32.7 / 32.9 | 99.5 / 33.5 / 32.3 | 0.9 / 0.0 / 0.0 |
| C5 | uniform | 99.8 / 95.2 / 99.4 | 80.5 / 51.9 / 99.1 | 100.0 / 93.4 / 99.0 | 74.2 / 57.0 / 98.9 | 0.2 / 2.8 / 0.8 |
| C5 | broad | 99.6 / 100.0 / 99.6 | 73.2 / 91.2 / 97.6 | 98.8 / 100.0 / 99.6 | 75.2 / 88.1 / 91.5 | 1.0 / 0.0 / 0.8 |

At k=13, p=0.2 suffix replacements flipped at least one prediction in 10/12 runs (range 0.0–4.2% of prompts). The paired net accuracy loss ranged from -0.2 to +1.1 points; positive means more correct-to-wrong than wrong-to-correct.

At k=13, p=0.8 suffix replacements flipped at least one prediction in 9/12 runs (range 0.0–13.6% of prompts). The paired net accuracy loss ranged from -0.3 to +13.4 points; positive means more correct-to-wrong than wrong-to-correct.

Regional plots: [C3, p=0.2](region-c3-p2.svg) · [C3, p=0.8](region-c3-p8.svg) · [C5, p=0.2](region-c5-p2.svg) · [C5, p=0.8](region-c5-p8.svg).

## Reading and rebuilding the data

[diagnostic.csv](diagnostic.csv) contains all 4,800 stage conditions, 1,024 prompts per supported condition. `hits/total` scores the first token against qₖ. Unsupported z has `total=0`, blank accuracy, and a skip reason. Per-residue JSON lists are indexed by residue starting at 0. `mean_realized_z` standardizes the observed mean raw sum using the uniform k-symbol mean and SD; it is not a per-prompt match. `correct_to_wrong` and `wrong_to_correct` are paired counts under each condition’s own label. Prediction flips compare token IDs, not correctness.

From the repository root, run `python -m looped.report_ood RUN_ROOT OUTPUT_DIR`. Input is one complete log per run, either top-level `*.jsonl` files or nested `metrics.jsonl`. Smoke paths and seed 88 are ignored. Errors on missing or duplicate run/condition/step prevent partial grids from being reported as complete.

Shared test draws make arm comparisons matched, but the three training seeds per counter are the replication units. Stage comparisons involve different checkpoints, target lengths, and input laws; these behavioral probes alone do not establish an internal algorithm or isolate a cause of failure.
