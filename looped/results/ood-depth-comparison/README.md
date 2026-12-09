# More passes through one tied block: C3 and C5 at length 25

All 36 models are included: two counters × two training arms × three matched seeds × three depths. Each model faces 4,096 fresh test sequences per law, with common test draws across arms and depths. **Strict accuracy** requires the first two generated tokens to be q₂₅ and EOS. Broader training draws 80% uniform sequences and 10% each from Binomial(n−1, .35) and Binomial(n−1, .65), in expectation. The test probabilities are held out.

## What changes relative to four passes?

**Uniform training:** 10 and 25 passes changed clean accuracy by **-0.1 / +10.9 points**, respectively, versus four. On the two extreme biases the changes were **-1.7 / +5.8 points**. These are unfiltered equal-weight means across counter/seed pairs (and both bias directions for the latter), not success rates.

**Broad training:** 10 and 25 passes changed clean accuracy by **-0.3 / -10.9 points**, respectively, versus four. On the two extreme biases the changes were **-4.1 / -9.4 points**. These are unfiltered equal-weight means across counter/seed pairs (and both bias directions for the latter), not success rates.

![Strict accuracy of all seeds at each tested depth](depth-by-seed.svg)

## Seed means and counts answer different questions

Each law column is **mean strict accuracy (%) · number of seeds strictly above 95% out of 3**. Both directions counts seeds passing on p=.2 **and** p=.8 individually, not on their average. Do not discard seeds that failed on uniform examples.

| Counter | Training | Passes | Uniform test | p=.2 test | p=.8 test | Both directions |
| --- | --- | --- | --- | --- | --- | --- |
| C3 | uniform | 4 | 55.30 · 1/3 | 45.34 · 0/3 | 51.99 · 0/3 | 0/3 |
| C3 | uniform | 10 | 55.09 · 1/3 | 45.43 · 0/3 | 44.95 · 0/3 | 0/3 |
| C3 | uniform | 25 | 77.14 · 2/3 | 60.95 · 0/3 | 59.49 · 0/3 | 0/3 |
| C3 | broad | 4 | 77.30 · 2/3 | 76.26 · 2/3 | 70.96 · 0/3 | 0/3 |
| C3 | broad | 10 | 77.12 · 2/3 | 62.28 · 0/3 | 68.20 · 0/3 | 0/3 |
| C3 | broad | 25 | 55.77 · 1/3 | 54.97 · 1/3 | 54.77 · 1/3 | 1/3 |
| C5 | uniform | 4 | 20.22 · 0/3 | 20.06 · 0/3 | 20.05 · 0/3 | 0/3 |
| C5 | uniform | 10 | 20.33 · 0/3 | 20.19 · 0/3 | 20.21 · 0/3 | 0/3 |
| C5 | uniform | 25 | 20.16 · 0/3 | 19.86 · 0/3 | 20.14 · 0/3 | 0/3 |
| C5 | broad | 4 | 20.27 · 0/3 | 19.89 · 0/3 | 19.99 · 0/3 | 0/3 |
| C5 | broad | 10 | 19.78 · 0/3 | 20.66 · 0/3 | 19.62 · 0/3 | 0/3 |
| C5 | broad | 25 | 19.97 · 0/3 | 19.84 · 0/3 | 20.04 · 0/3 | 0/3 |

## Matched changes by training seed

Each cell is **10 minus 4 / 25 minus 4** in percentage points, using the same counter, training distribution, seed, and test law. A positive value means the deeper model scored higher. The [combined CSV](combined.csv) includes all 180 cells, including p=.4 and .6, exact counts, strict and paper accuracies, and the matched contrasts.

| Counter | Training | Seed | Uniform Δ | p=.2 Δ | p=.8 Δ |
| --- | --- | --- | --- | --- | --- |
| C3 | uniform | 42 | +0.00 / +66.60 | +0.00 / +34.79 | +0.00 / +45.04 |
| C3 | uniform | 43 | -66.94 / -66.94 | -36.06 / -36.06 | -55.35 / -55.35 |
| C3 | uniform | 44 | +66.31 / +65.87 | +36.35 / +48.10 | +34.23 / +32.81 |
| C3 | broad | 42 | +66.99 / +66.92 | +46.83 / +64.84 | +43.12 / +64.26 |
| C3 | broad | 43 | -2.00 / -65.97 | -26.17 / -66.11 | +8.25 / -53.20 |
| C3 | broad | 44 | -65.55 / -65.55 | -62.60 / -62.60 | -59.62 / -59.62 |
| C5 | uniform | 42 | -0.12 / -0.12 | -0.42 / -0.42 | +0.29 / +0.29 |
| C5 | uniform | 43 | +0.90 / +1.73 | +0.24 / -0.32 | -0.93 / -0.68 |
| C5 | uniform | 44 | -0.46 / -1.81 | +0.56 / +0.15 | +1.10 / +0.66 |
| C5 | broad | 42 | -0.56 / -0.90 | +0.98 / -0.15 | -0.59 / +0.15 |
| C5 | broad | 43 | -0.02 / +0.00 | +0.00 / +0.00 | +0.00 / +0.00 |
| C5 | broad | 44 | -0.90 / +0.00 | +1.34 / +0.00 | -0.51 / +0.00 |

## Scope and reproduction

Within each counter these models reuse the same single block, so increasing the pass count does **not** increase trainable parameters. It **does** increase block evaluations per update and per decoded token. Residual output projections also start at different scales: initialization SD is `0.02 / sqrt(2 × passes)`. This is an equal-update comparison of the depth configurations, not an equal-compute comparison or an isolated estimate of iteration count with initialization held fixed. Three seeds per counter are descriptive evidence, not a precise success probability.

From the repository root: `python -m looped.compare_ood_depth FINAL_4 FINAL_10 FINAL_25 OUTPUT_DIR`. Pass the three per-depth `final.csv` paths in that order; depth labels and the entire matched grid are checked before writing outputs.
