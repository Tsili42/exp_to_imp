# One block, four passes: final counter accuracy

All thirteen looped runs finished 50,000 updates. With the left curriculum, C5 succeeded on uniform inputs in 3/3 seeds at T=15 and 2/3 at T=25. C3 also succeeded in 3/3 seeds at T=15 and 2/3 at T=25 on uniform inputs. Neither task had a seed above 95% on shifted inputs at T=25.

Each cell shows **uniform / shifted** direct-answer accuracy as percentages on 4,096 fresh test sequences per distribution. Greedy from symbols and q0; success requires >95%, not ≥95%. For all thirteen runs the stricter two-token criterion (correct final state, EOS) and the paper-style score agreed.

| Task | Training | Seed 42 | Seed 43 | Seed 44 | Successful seeds, uniform / shifted |
|---|---|---:|---:|---:|---:|
| C5, T=15 | Left removal | 99.93 / 97.80 | 99.66 / 97.00 | 99.83 / 87.11 | 3 of 3 / 2 of 3 |
| C5, T=25 | Left removal | 99.46 / 73.07 | 20.02 / 19.56 | 99.66 / 44.31 | 2 of 3 / 0 of 3 |
| C3, T=15 | Left removal | 99.88 / 98.44 | 99.90 / 99.73 | 99.83 / 99.61 | 3 of 3 / 3 of 3 |
| C3, T=25 | Left removal | 99.15 / 60.13 | 32.76 / 33.74 | 99.39 / 63.13 | 2 of 3 / 0 of 3 |
| C5, T=15 | Direct | 20.46 / 19.48 | — | — | 0 of 1 / 0 of 1 |

The published four-layer C5 baseline cleared 95% on 90% / 77% of seeds (uniform / shifted) at length 15 and 37% / 7% at length 25 ([Fig. 2](https://arxiv.org/html/2606.20937v2#S3.F2), 30 seeds per configuration). Those are success rates, not accuracies. This three-seed check establishes that the shared block can internalize by the paper’s empirical criterion, not that weight sharing improves the probability of success or that the resulting circuit computes modular sums exactly.

Training used commit `de7af60845d1329c1e57e16f24131afcd633cbdf` for the initial ten runs and `bbb5b7b7e8f50e09bd52572415e954ddf0ee296f` for the three C3 T=25 follow-ups, with PyTorch 2.15.0+cu132, and one H100 per model. See the [training protocol](../../README.md). [final.csv](final.csv) contains exact metrics, parameter counts and job IDs. Each JSONL contains the run configuration, mean training cross-entropy, end-of-stage prefix-sum probes, and final evaluation. No model weights are included.
