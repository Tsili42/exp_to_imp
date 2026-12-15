# Self-generated left removal vs. supervised left removal

Forty new four-untied-block runs at `a9f3291`. Compare with the archived four-block `-Vbase` runs at `61ba055` in `../nextlat-untied4/metrics` (no latent objective). Each row uses seeds 42–51, 50,000 updates, batch size 128, dropout .1, uniform inputs and stagewise optimizer resets. The first stage trains on true CoT. At each later stage the previous model greedily labels the new examples **before** training starts; only the first predicted state is removed. Stage lengths and prompt RNG grouping are preserved. See [protocol](../../README.md#self-trained-left-removal). Training update counts, not forward-pass counts, are matched. Repeated seeds need not reproduce bitwise across runs.

Each cell gives **vanilla → self-trained**. A success requires more than 95% correct final states before the first EOS under unconstrained greedy generation. No EOS counts as failure. The independent final test uses 4,096 prompts per law. Requiring the direct answer immediately followed by EOS gave identical success classifications in these comparisons. Means include all runs, not just IID successes.

| Counter | T | IID successes /10 | p=.8 successes /10 | p=.2 successes /10 | IID mean (%) | p=.8 mean (%) |
|---|---:|---:|---:|---:|---:|---:|
| C3 | 15 | 3 → 8 | 2 → 4 | 2 → 4 | 53.2 → 91.8 | 52.3 → 84.4 |
| C3 | 25 | 5 → 3 | 0 → 0 | 0 → 0 | 66.0 → 52.9 | 49.6 → 41.7 |
| C5 | 15 | 8 → 9 | 7 → 7 | 7 → 7 | 83.9 → 92.0 | 81.4 → 88.4 |
| C5 | 25 | 4 → 4 | 0 → 0 | 0 → 0 | 51.8 → 51.7 | 36.1 → 38.9 |

The largest short-horizon gain is C3 IID. Among the 3 vanilla and 8 self-trained IID successes in that cell, p=.8 accuracy averages 96.9% and 92.9%, respectively. These are small, differently selected subsets; the increase in unconditional OOD accuracy does not establish improved robustness. At T=25 neither curriculum clears 95% on either extreme shift for either counter.

## What do models learn when they fail?

For T=25, all IID failures finish close to chance. The difference is in how well they fit the targets they see. The table selects failures **separately within each arm**. CE is the median across models of each model’s mean training cross-entropy over the last 500 updates, including the EOS target, in nats/token. Vanilla CE is on correct targets, self-trained CE on generated targets. It is not a common test loss.

| Counter | Failures vanilla / self | CE vanilla / self | Self: stage 24–25 agreement | Self: identical wrong state / previous mistakes | Self: largest label frequency |
|---|---:|---:|---:|---:|---:|
| C3 | 5 / 7 | .550 / .040 | 97.7% | 4,660 / 4,767 | 33.8% |
| C5 | 6 / 6 | .805 / .028 | 95.3% | 4,663 / 4,903 | 20.1% |

Agreement compares unconstrained final predictions at consecutive stages on the same held-out 1,024 uniform prompts per run. The last column averages the frequency of the most common generated label in each failing run’s final-stage training data. High agreement is not just a constant prediction. The pattern is consistent with learning an incorrect but reproducible mapping. Vanilla controls lack fixed repeated panels, so the difference in persistence itself is **not** identified. The labels are accurate early on: across the ten T=25 runs, only 4 C3 and 221 C5 retained suffixes out of 2,560,000 per counter were incorrect at stage 2. By stage 25 the mean training-label error is 47.1% for C3 and 48.2% for C5, largely driven by the failures.

Teacher grammar overrides (state slots then EOS) affected 0/59,733,760 C3 and 1/59,733,760 C5 prompts at T=15, 1/61,440,000 C3 and 0/61,440,000 C5 at T=25. No examples were filtered or relabeled with truth. Evaluation had no grammar constraint.

## Reproduction and files

From the repository root run `python3 looped/report_self_training.py` with both metrics directories available. The forty gzipped JSONL files are the complete training metrics, not model weights. `L4` in legacy queue filenames denotes depth; setup records confirm four distinct blocks. For each counter:

- `C*-curves.html` opens offline. Choose T and the arm for individual traces; toggle 0–10 seeds and inspect each stage. Both means always use ten seeds.
- `C*-summary.csv`: final-law means, sample SDs and success counts; `C*-final.csv`: per-run scores, joint IID/.2/.8 success, CE and paired last-step diagnostics. `teacher_mode` is the most frequent label's share, not its ID. Blank diagnostics were unavailable in the controls.
- `C*-stages.csv`: headline stage-end autoregressive scores on new prompts per stage. `C*-labels.csv`: fraction correct in generated training sets, by receiving stage. `C*-paired.csv`: transition rates on separate panels repeated at every stage, with all prompts in the denominator. A repeated prompt is not an independent model. Values are fractions unless stated otherwise.
