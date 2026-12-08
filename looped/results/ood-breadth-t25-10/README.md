# Does broader training transfer to held-out symbol biases?

Matched left-removal runs on C3 and C5, length 25, one block used 10 times. Broader training keeps 80% of sequences uniform in expectation and samples 10% each from iid Binomial(n−1, .35) or Binomial(n−1, .65), with one component per sequence. None of the four fixed test probabilities is a training component.

## Final greedy accuracy

Each entry below is a percentage on 4,096 sequences per test law; each model received 50,000 updates. Primary metric: **strict direct answer**, the first two generated tokens must be the correct q₂₅ and EOS. [final.csv](final.csv) also includes exact hit counts, the paper metric (correct state immediately before first EOS), first-token accuracy, EOS rate and mean emitted length. No seeds are filtered.

Paper and strict accuracy differ in 2/60 run × law cells (largest absolute gap 0.10 points).

**C3, broad minus uniform** (points; seeds 42 / 43 / 44): clean **+67.0 / +65.0 / -65.9**; mean of the two extreme held-out laws (.2, .8) **+45.0 / +50.4 / -35.3**. The mean weights both shift directions equally; see each direction below.

**C5, broad minus uniform** (points; seeds 42 / 43 / 44): clean **-0.6 / -0.4 / -0.7**; mean of the two extreme held-out laws (.2, .8) **+0.2 / +0.4 / -0.7**. The mean weights both shift directions equally; see each direction below.

Among the 6 matched counter/seed pairs with at least one arm at or below 95% on clean, broad training improved the mean of the two extreme laws in 4/6 (change range -35.25 to +50.42 points).

| Counter | Training | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 42 | 32.76 | 33.33 | 31.74 | 34.13 | 33.74 |
| C3 | uniform | 43 | 32.76 | 33.33 | 31.74 | 34.13 | 33.74 |
| C3 | uniform | 44 | 99.73 | 69.65 | 98.24 | 99.07 | 67.36 |
| C3 | broad | 42 | 99.76 | 80.15 | 99.76 | 99.66 | 76.90 |
| C3 | broad | 43 | 97.78 | 73.32 | 97.02 | 98.00 | 94.58 |
| C3 | broad | 44 | 33.81 | 33.37 | 35.01 | 33.08 | 33.13 |
| C5 | uniform | 42 | 20.46 | 19.82 | 20.90 | 20.95 | 20.14 |
| C5 | uniform | 43 | 20.04 | 20.29 | 21.09 | 20.51 | 19.56 |
| C5 | uniform | 44 | 20.48 | 20.46 | 19.87 | 20.14 | 20.92 |
| C5 | broad | 42 | 19.90 | 20.80 | 18.38 | 19.85 | 19.56 |
| C5 | broad | 43 | 19.65 | 20.56 | 18.02 | 19.48 | 20.04 |
| C5 | broad | 44 | 19.78 | 20.63 | 20.51 | 20.92 | 19.26 |

**Seeds strictly above 95% direct-answer accuracy**, out of three, separately for each test law. The uniform column measures clean success; the others test held-out shifts.

| Counter | Training | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 1 | 0 | 1 | 1 | 0 |
| C3 | broad | 2 | 0 | 2 | 2 | 0 |
| C5 | uniform | 0 | 0 | 0 | 0 | 0 |
| C5 | broad | 0 | 0 | 0 | 0 | 0 |

**Matched changes** (broad minus uniform, percentage points). A run failing the clean threshold remains in all comparisons.

| Counter | Seed | Uniform | p=.2 | p=.4 | p=.6 | p=.8 |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | 42 | +66.99 | +46.83 | +68.02 | +65.53 | +43.16 |
| C3 | 43 | +65.01 | +39.99 | +65.28 | +63.87 | +60.84 |
| C3 | 44 | -65.92 | -36.28 | -63.23 | -65.99 | -34.23 |
| C5 | 42 | -0.56 | +0.98 | -2.51 | -1.10 | -0.59 |
| C5 | 43 | -0.39 | +0.27 | -3.08 | -1.03 | +0.49 |
| C5 | 44 | -0.71 | +0.17 | +0.63 | +0.78 | -1.66 |

## Does distance from the uniform prefix distribution explain the stage trend?

The target at stage k is qₖ, not q₂₅. With fixed prefix p, the expected raw-sum shift in uniform standard deviations grows as √k. Two controls use uniform suffixes: **fixed sum** samples uniform prefixes conditional on exact sums chosen near target z, balanced over residues (nearest feasible sum for each residue); **fixed drift** changes binomial pₖ with k to hold the expected z constant, not the realized sum, variance or residue composition. Thus even equal target z does not match the full test laws.

Below: change in first-state accuracy (points) from k=8 to k=24 for the positive shift, each triplet in seed order 42 / 43 / 44. These fixed stages avoid empty suffixes. Full trajectories for both signs distinguish shared trends from seed-specific failures.

| Counter | Training | Uniform | p=.8 prefix | Sum z=+2 | Mean drift z=+2 |
| --- | --- | --- | --- | --- | --- |
| C3 | uniform | -66.2 / -66.7 / -0.3 | -60.9 / -63.6 / -39.0 | -66.3 / -67.3 / -6.0 | -63.0 / -68.2 / -8.9 |
| C3 | broad | -1.1 / +0.0 / +0.6 | -14.7 / +0.4 / -1.5 | -0.6 / -0.1 / +0.0 | -1.5 / +1.0 / -1.8 |
| C5 | uniform | -78.3 / -79.4 / -80.8 | -67.8 / -76.6 / -70.9 | -75.6 / -79.1 / -79.2 | -75.5 / -77.2 / -74.4 |
| C5 | broad | -78.3 / -80.5 / -79.2 | -79.8 / -69.8 / -78.1 | -79.1 / -77.4 / -79.9 | -74.9 / -79.3 / -81.3 |

Across both directions, fixed-p prefix accuracy fell by more than 5 points from k=8 to 24 in 20/24 run × direction comparisons. Among those 20, the same-size decline was absent in 3 with conditioned sums near z=±2 and in 3 with matched expected drift. The 5-point cutoff is descriptive, not a significance test.

Distance plots: [C3, p=0.2](distance-c3-p2.svg) · [C3, p=0.8](distance-c3-p8.svg) · [C5, p=0.2](distance-c5-p2.svg) · [C5, p=0.8](distance-c5-p8.svg).

## Can changing a label-irrelevant suffix change the prediction?

The prefix-only and both-region perturbations can change the correct class. Only suffix-only keeps the identical prefix and label: a paired token flip there demonstrates dependence on this suffix intervention, whereas an accuracy difference can hide offsetting errors and repairs. A low flip rate in an inaccurate run may also reflect a near-constant predictor. k=25 has no suffix; it is excluded from this comparison.

At the midpoint (k=13, p=.8), each triplet gives the three seeds (42 / 43 / 44), in percent. The regional plots give **both** accuracy and paired flips for all perturbations and intermediate stages, at p=.2 and .8.

| Counter | Training | Uniform acc. | Prefix acc. | Suffix acc. | Both acc. | Suffix flips |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 34.4 / 32.7 / 99.9 | 34.2 / 33.4 / 91.4 | 34.4 / 32.6 / 100.0 | 34.2 / 33.5 / 91.0 | 0.0 / 0.1 / 0.1 |
| C3 | broad | 99.8 / 99.7 / 32.9 | 88.5 / 97.3 / 32.3 | 99.7 / 99.7 / 32.9 | 86.8 / 96.9 / 32.3 | 0.5 / 0.2 / 0.0 |
| C5 | uniform | 20.5 / 20.5 / 99.9 | 21.1 / 21.1 / 82.2 | 20.5 / 20.5 / 98.2 | 21.1 / 21.1 / 78.5 | 0.0 / 0.0 / 1.7 |
| C5 | broad | 99.6 / 22.1 / 98.7 | 99.9 / 21.0 / 99.5 | 99.4 / 21.9 / 91.9 | 98.8 / 20.9 / 95.2 | 0.6 / 0.4 / 7.6 |

At k=13, p=0.2 suffix replacements flipped at least one prediction in 6/12 runs (range 0.0–1.3% of prompts). The paired net accuracy loss ranged from -0.7 to +1.3 points; positive means more correct-to-wrong than wrong-to-correct.

At k=13, p=0.8 suffix replacements flipped at least one prediction in 8/12 runs (range 0.0–7.6% of prompts). The paired net accuracy loss ranged from -0.1 to +6.8 points; positive means more correct-to-wrong than wrong-to-correct.

Regional plots: [C3, p=0.2](region-c3-p2.svg) · [C3, p=0.8](region-c3-p8.svg) · [C5, p=0.2](region-c5-p2.svg) · [C5, p=0.8](region-c5-p8.svg).

## Reading and rebuilding the data

[diagnostic.csv](diagnostic.csv) contains all 4,800 stage conditions, 1,024 prompts per supported condition. `hits/total` scores the first token against qₖ. Unsupported z has `total=0`, blank accuracy, and a skip reason. Per-residue JSON lists are indexed by residue starting at 0. `mean_realized_z` standardizes the observed mean raw sum using the uniform k-symbol mean and SD; it is not a per-prompt match. `correct_to_wrong` and `wrong_to_correct` are paired counts under each condition’s own label. Prediction flips compare token IDs, not correctness.

From the repository root, run `python -m looped.report_ood RUN_ROOT OUTPUT_DIR`. Input is one complete log per run, either top-level `*.jsonl` files or nested `metrics.jsonl`. Smoke paths and seed 88 are ignored. Errors on missing or duplicate run/condition/step prevent partial grids from being reported as complete.

Shared test draws make arm comparisons matched, but the three training seeds per counter are the replication units. Stage comparisons involve different checkpoints, target lengths, and input laws; these behavioral probes alone do not establish an internal algorithm or isolate a cause of failure.

[Uniform-training-only learning curves: 10 passes, T=25, C3/C5 (PDF and plot data)](uniform-training-curves/README.md).
