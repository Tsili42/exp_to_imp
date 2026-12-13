# One shared block, 4/10/25 passes: CE + 0.01 H(mean attention)

**The penalty reduced IID success from 53/120 to 27/120, and p=.8 success from 31/120 to 23/120.** The main loss came early in left removal, not just on shifted inputs. At T=25 only one regularized run learned the direct task, and neither condition had a >95% success at p=.8 or p=.2. At T=15 there was one promising subgroup at 25 passes, but it did not beat the original four-pass CE-only model.

[Full autoregressive curves](curves.svg) · [Attention curves](attention.svg) · [By depth](by_depth.csv) · [By counter](summary.csv) · [All final scores](final.csv) · [Stage scores](stage_eval.csv) · [Per-pass entropy](pass_entropy.csv)

## Final evaluation

Entries show **CE only → CE + 0.01 H**, out of 20 runs per row (10 C3 and 10 C5). Success requires strictly more than 95% on 4,096 fresh prompts per input law. “All three” requires success on uniform, p=.8 and p=.2 in the same trained model. Scores come from full greedy generation from symbols + q₀, with no teacher states. Direct-answer success (q_T immediately followed by EOS) and success on the final state before the first EOS make identical >95% decisions across this grid, although individual accuracies can differ. Means use final-state accuracy.

| T | Passes | IID | p=.8 | p=.2 | All three | Mean IID | Mean p=.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | 4 | 17 → 6 | 15 → 4 | 15 → 5 | 15 → 3 | 87.7% → 48.6% | 84.9% → 47.7% |
| 15 | 10 | 12 → 8 | 10 → 7 | 9 → 8 | 7 → 7 | 70.3% → 55.2% | 69.3% → 54.6% |
| 15 | 25 | 11 → 12 | 6 → 12 | 7 → 11 | 5 → 11 | 66.6% → 69.0% | 63.7% → 68.4% |
| 25 | 4 | 9 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 58.2% → 29.9% | 44.3% → 28.6% |
| 25 | 10 | 2 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 33.2% → 26.7% | 29.9% → 26.7% |
| 25 | 25 | 2 → 1 | 0 → 0 | 0 → 0 | 0 → 0 | 33.3% → 30.1% | 30.9% → 29.4% |

Across all depths and lengths, p=.2 successes were 31 → 24; success on all three laws was 27 → 21, out of 120. Mean final-state accuracy across the grid dropped from 58.2% to 43.3% IID and 53.8% to 42.6% at p=.8. These averages give equal weight to every configuration, not to individual test draws.

**The T=15, 25-pass exception.** The p=.8 count increased for both counters (C3: 4 → 8; C5: 2 → 4). However, C3 mean p=.8 accuracy increased from 71.5% to 85.5%, whereas C5 decreased from 55.9% to 51.3%. Conditional on solving IID, 12/12 regularized runs passed p=.8 versus 6/11 controls. These are different selected subsets. The unconditional increase from 6/20 to 12/20 is exploratory: among matched (counter, seed) pairs, 9 succeeded only with the penalty and 3 only without. This small post-hoc subgroup is not conclusive. At the same length the original CE-only four-pass model still had 15/20 successes on all three laws versus 11/20 for the regularized 25-pass model.

## Where training diverged

Stage scores below are the number of runs above 95% **autoregressive final-state accuracy** on 1,024 IID prompts per stage, out of 60 per row. The final column is a separate 4,096-prompt evaluation. Stage 1 is the full chain. No first-token probe enters these curves or scores.

| T | λ | Stage 1 | Stage 5 | Stage 10 | End (independent) |
|---|---:|---:|---:|---:|---:|
| 15 | 0 | 60 | 59 | 44 | 40 |
| 15 | .01 | 60 | 46 | 25 | 26 |
| 25 | 0 | 60 | 59 | 43 | 13 |
| 25 | .01 | 56 | 17 | 4 | 1 |

For T=25, the four-pass model is especially stark: **20/20** regularized runs solved the full chain, but **0/20** were above threshold at stage 5, versus **19/20** CE-only. Low IID–OOD gaps among runs near chance are not evidence of robust generalization. With only one regularized T=25 IID success, there is little evidence about generalization conditional on learning that task.

The regularized T=25 runs already had mean head-averaged entropy of 1.635 nats on pass 1, 0.149 on pass 2 and 0.024 on the last pass in the final training window of stage 1 (averaged across depths, counters and seeds). Across all passes the corresponding average was 0.177 nats; it fell to 0.044 by stage 5 and 0.0053 at the end. At the end the mean self-attention mass was 7.8% across all queries and 27.6% at q₀. Attention was highly concentrated, but not always on self. These logs do not identify which keys were used, whether their identities changed during removal, or what caused the failures. The original controls did not log attention entropy, and query support changes with the stage.

## Protocol and reproduction

- [Training code at 5e213be](https://github.com/Tsili42/exp_to_imp/commit/5e213bee5e12e90a2b208264f72af23e1f6a1e53) · [loss definition](../../attention_entropy.md) · [runner](../../run_tied_attention_entropy.sh) · [archived controls](../seeds10-stage-eval). Each new run used one tied block from scratch, the specified pass count from update one, uniform left removal, 50,000 updates of 128 fresh sequences, dropout .1, seeds 42–51. The controls used the same settings and evaluation seeds, with additional diagnostic logging, and are historical, not concurrent reruns. The budget is update-matched, not FLOP-matched. GPU runs need not reproduce exactly.
- On each application of the shared block, average the 128 causal head probabilities before dropout, then compute row entropy in nats, including self. Average over examples, queries and **passes**; add 0.01 times that scalar to CE from step one. This is not entropy over a mixture of passes, a sum over depth, or a thresholded penalty. No shifted training; final evaluation additionally uses independent Binomial(n−1,p) symbols for p=.2, .4, .6 and .8.
- All four jobs passed 42 tests, a full-width 25-pass save/resume check and short three-depth archive checks before their production queue. Each new [compressed log](metrics/) was SHA-256 checked against the cluster archive and verified for configuration, step count, per-pass logging, loss decomposition and all stage evaluations.
- From the repository root, `python looped/report_tied_attention_entropy.py` regenerates the CSVs and figures from the two sets of 120 logs. `stage_eval.csv` joins generated measurements to the last logged training window at each stage. `pass_entropy.csv` has one entry per application for the regularized runs. Missing attention fields for controls are left blank, not zero. See `by_depth.csv` for all four shift strengths and results among IID successes.
