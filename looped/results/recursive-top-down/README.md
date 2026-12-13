# Top-down recursive removal with endpoint positions

**The final contraction no longer caused an IID collapse. OOD accuracy fell well before it.** C3 passed the final IID criterion in 40/40 runs at both lengths. C5 passed in 40/40 at T=15 and 39/40 at T=25. For each counter and length, every run that passed the penultimate IID evaluation still passed the final stage's IID evaluation. At T=25, only 1/40 C3 and 3/40 C5 runs were still above 95% at p=.8 *before* removing the last return.

| Counter | Interactive curves | Ten-seed summaries | Per-run finals | Stage means | Per-run stages |
|---|---|---|---|---|---|
| C3 | [HTML](C3-curves.html) | [CSV](C3-summary.csv) | [CSV](C3-final.csv) | [CSV](C3-stage-means.csv) | [CSV](C3-stages.csv) |
| C5 | [HTML](C5-curves.html) | [CSV](C5-summary.csv) | [CSV](C5-final.csv) | [CSV](C5-stage-means.csv) | [CSV](C5-stages.csv) |

Download either standalone HTML file and open it in a browser. No network connection is needed. Select a model, length, main curriculum and comparison, and choose 0–10 individual trajectories or toggle specific seed IDs. The mean uses all ten seeds regardless of the selection. Moving the stage cursor updates the input to the root, position IDs, final-state accuracy and training loss. To see the difference between the two recursive schedules, select the penultimate stage and switch the main curriculum without moving the cursor.

## Final accuracy

Counts are **IID / p=.8 / p=.2** out of **10** training seeds; success requires strictly more than 95% accuracy. The mean percentages use the same law order, and ± denotes one **sample standard deviation across training seeds** on p=.8, in percentage points, not test-sample uncertainty. U4 means four independent layers; L4, L10 and L25 mean one shared block applied 4, 10 and 25 times from update one. The two historical comparisons are ordinary left removal and shortest-span-first recursive removal with local positions (bottom-up).

### C3

| T | Model | Ordinary left | Bottom-up, local | Top-down, endpoint | Top-down mean IID / p=.8 ± SD / p=.2 |
|---:|:---|---:|---:|---:|---:|
| 15 | U4 | 3 / 2 / 2 | 0 / 0 / 0 | 10 / 4 / 10 | 100.0 / 91.4 ± 7.0 / 97.1 |
| 15 | L4 | 10 / 10 / 10 | 1 / 0 / 1 | 10 / 5 / 8 | 99.9 / 91.0 ± 8.5 / 95.5 |
| 15 | L10 | 6 / 4 / 6 | 0 / 0 / 0 | 10 / 2 / 6 | 99.9 / 85.8 ± 10.0 / 93.6 |
| 15 | L25 | 6 / 4 / 4 | 0 / 0 / 0 | 10 / 2 / 5 | 99.8 / 85.1 ± 11.4 / 93.4 |
| 25 | U4 | 5 / 0 / 0 | 1 / 0 / 0 | 10 / 0 / 0 | 99.6 / 60.3 ± 19.3 / 67.0 |
| 25 | L4 | 6 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.4 / 52.5 ± 15.5 / 60.6 |
| 25 | L10 | 2 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.7 / 67.1 ± 19.9 / 71.2 |
| 25 | L25 | 2 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.7 / 56.8 ± 19.6 / 69.4 |

At T=15, mean p=.8 accuracy improved from 73.6% with ordinary left to 88.3% with top-down, yet the >95% count fell from 20/40 to 13/40. Joint success on IID and **both** extreme shifts fell from 18/40 to 11/40. At T=25 the new mean IID accuracy was 99.59%; mean p=.8 was 59.19% and mean p=.2 was 67.06%. None passed either extreme shift. The ten-pass model had the best mean p=.8 at T=25, but the differences among depths are small relative to the run-to-run spread.

### C5

| T | Model | Ordinary left | Bottom-up, local | Top-down, endpoint | Top-down mean IID / p=.8 ± SD / p=.2 |
|---:|:---|---:|---:|---:|---:|
| 15 | U4 | 8 / 7 / 7 | 0 / 0 / 0 | 10 / 3 / 1 | 99.8 / 85.2 ± 13.3 / 83.8 |
| 15 | L4 | 7 / 5 / 5 | 1 / 0 / 0 | 10 / 1 / 2 | 99.6 / 79.8 ± 13.1 / 91.8 |
| 15 | L10 | 6 / 6 / 3 | 0 / 0 / 0 | 10 / 4 / 5 | 99.9 / 90.2 ± 8.2 / 91.3 |
| 15 | L25 | 5 / 2 / 3 | 0 / 0 / 0 | 10 / 6 / 2 | 99.9 / 91.3 ± 11.4 / 89.0 |
| 25 | U4 | 4 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.5 / 51.2 ± 18.2 / 46.0 |
| 25 | L4 | 3 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.5 / 64.6 ± 24.2 / 54.8 |
| 25 | L10 | 0 / 0 / 0 | 0 / 0 / 0 | 10 / 0 / 0 | 99.7 / 73.4 ± 16.8 / 62.3 |
| 25 | L25 | 0 / 0 / 0 | 0 / 0 / 0 | 9 / 2 / 2 | 91.5 / 62.7 ± 32.4 / 66.5 |

At T=15, mean p=.8 accuracy improved from 68.8% with ordinary left to 86.6% with top-down; the >95% count fell from 20/40 to 14/40. Joint success on IID and both extremes fell from 17/40 to 2/40. At T=25, all the extreme-shift successes came from L25. Two passed p=.8 and two passed p=.2, but only one passed **both** plus IID. L10 had higher mean p=.8 accuracy than L25. There is no clear monotone benefit from additional passes.

## When does OOD accuracy fall?

These are **stage-end means** at T=25, within each counter, equally weighting the four models and ten runs per model. The final scores above use a fresh evaluation draw and are not copied from the last stage. The displayed root operands are raw symbols plus previously generated state IDs; no teacher answers are used at evaluation.

| Stage | Root input | C3 IID | C3 p=.8 | C5 IID | C5 p=.8 |
|---:|:---|---:|---:|---:|---:|
| 15 | 7 symbols + 9 states | 99.7% | 99.4% | 97.5% | 96.5% |
| 18 | 13 symbols + 6 states | 99.7% | 96.1% | 97.5% | 93.3% |
| 20 | 17 symbols + 4 states | 99.7% | 86.9% | 97.5% | 84.3% |
| 23 | 23 symbols + 1 state | 99.6% | 66.3% | 97.5% | 68.5% |
| 24 | 25 symbols | 99.6% | 58.8% | 97.6% | 62.5% |

For C3, 40/40 runs exceeded 95% IID at every stage but none passed the final p=.8 test. For C5, 38/40 exceeded 95% IID at every stage and 37 of those still failed p=.8. This separates poor shifted performance from an inability to fit the uniform task. It does not identify the learned algorithm. Exposing more raw symbols at the root coincides with more OOD errors; the causal mechanism is not measured.

**Interpretation constraint:** this study changes **both** contraction order and positions. At the penultimate T=25 stage, the bottom-up root saw 12 symbols and one return for symbols 13–25, then jumped to 25 symbols. The top-down root sees 23 symbols and one return for symbols 24–25, then adds just one operand. Its q₀ query always has position ID 25, including the final dense task. These data alone cannot tell whether smoother contraction, fixed endpoint IDs or their interaction accounts for the improvement.

## Protocol and reproduction

- [Source used in training](https://github.com/Tsili42/exp_to_imp/commit/179763463427a51e35499c122c7f5cc43c4e84f0) · [top-down schedule](../../README.md#recursive-cot-top-down-removal) · [runner](../../run_recursive_grid.sh) · [raw 160 logs](metrics/). The agent's original top-down implementation is [c6914ef9](https://github.com/Tsili42/exp_to_imp/commit/c6914ef9be4ca5cd4070ceffdd04fa501a59dd74).
- `--curriculum recursive-top-down --recursive-positions endpoint --stage-eval 4096 --bias-sweep --short-row-attention --attention-entropy 0 --log-every 100`. The four production jobs ran the U4 and L4/L10/L25 grid for each (n,T), 10 seeds 42–51. All runs trained from scratch on uniform inputs only, 50,000 updates with 128 new trees per update, 512-wide pre-LN decoder, 128 heads, 2048-wide MLP, dropout .1, BF16, AdamW at .0003 with optimizer resets on stage changes. No entropy penalty or other auxiliary loss. Same data and update budget, not equal compute.
- Non-root internal nodes are removed in breadth-first order, left to right. The surviving nodes execute bottom-up, each in its own context. The root reads k+1 operands at stage k; all surviving children remain binary. A return is re-embedded at its rightmost leaf's zero-based position. Every q₀ has ID T, and the teacher root answer uses T+1 to predict EOS. Binary child and longer root rows run separately, with one token-mean CE over their supervised logits. Training uses the explicit short-row kernel on child rows and on the root through stage 9, then standard SDPA for the root. This batching can affect rounding and dropout draws. All evaluation uses standard SDPA.
- Both recursive schedules have T−1 stages, with the last two update slots combined into the direct task (6,668 updates for T=15; 4,000 for T=25). Final evaluation is the same unrestricted dense task as ordinary left. Wrong valid child returns propagate at intermediate stages; invalid returns count as failures. Accuracy uses the state before the first EOS after full greedy generation (`paper_acc`). Final direct accuracy (`strict_acc`) requires q_T and EOS immediately. Both give identical >95% decisions in all five final distributions across these runs and controls. IID is uniform; shifted symbols are independent Binomial(n−1,p) draws for p=.2,.4,.6,.8. Stage evaluation uses IID and .8 only.
- Historical [bottom-up, local](../recursive-left) controls also used 4,096 examples per law per stage. Ordinary controls are [tied](../seeds10-stage-eval) and the `-Vbase` subset of [untied](../nextlat-untied4), with 1,024 per stage. Every arm uses 4,096 fresh examples per law for the final evaluation. Scores are unselected over seeds, not the best checkpoints. Per-run replication and the fixed evaluation inputs matter; the test draws do not replace additional training seeds.
- The GPU pilot passed 63 tests, a full-size interrupted and resumed 25-pass run, and a 16-run short queue. Every production archive was SHA-256 verified and checked for the revision, settings, per-stage operand expansion, endpoint IDs and complete evaluation data. No production runs failed. To regenerate all three comparison arms, run `python looped/report_recursive_left.py --with-top-down` from the repository root. No PyTorch or GPU is needed to render the reports. Loss plots round log10 CE to .001, with a display floor of 10⁻⁷. The archives preserve original values.
