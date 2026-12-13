# CE plus entropy of head-averaged attention

**None of the three fixed penalties improved both IID and shifted success in this grid.** At T=25, 9 of 20 CE-only runs solved IID versus 2, 1 and 0 of 20 as λ increased. Neither baseline nor regularized runs passed either p=.8 or p=.2 at T=25. At T=15 the weakest penalty gave one more IID success but one fewer p=.8 success.

[Objective and protocol](../../attention_entropy.md) · [Autoregressive curves](curves.svg) · [Initial-state attention](attention.svg) · [Summary](summary.csv) · [Final scores](final.csv) · [Stage scores](stage_eval.csv)

## Results

Each entry is **IID / p=.8 / p=.2**: number of seeds out of 10 above 95% accuracy on 4,096 greedy decodes per law. The stricter direct-answer criterion (q_T immediately followed by EOS) and the final-state-before-first-EOS criterion give identical success decisions on these three laws. The actual scores are recorded separately. Uniform training only; shifted symbols are iid Binomial(n−1,p).

| Counter | T | CE only | λ=.001 | λ=.01 | λ=.1 |
|---|---:|---:|---:|---:|---:|
| C3 | 15 | 3 / 2 / 2 | 5 / 3 / 5 | 3 / 2 / 3 | 1 / 1 / 0 |
| C5 | 15 | 8 / 7 / 7 | 7 / 5 / 4 | 6 / 5 / 5 | 1 / 0 / 0 |
| C3 | 25 | 5 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| C5 | 25 | 4 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 |
| Pooled, out of 40 | Both | 20 / 9 / 9 | 14 / 8 / 9 | 10 / 7 / 8 | 2 / 1 / 0 |

Joint direct-answer success on **all three** laws: 8, 6, 7 and 0 of 40 in the same order. These are small cells and the same seed labels recur across settings. The control is historical, not a simultaneous rerun. At T=25 there are too few regularized IID successes to infer much about OOD performance conditional on learning the task.

| T | λ | Mean IID | Mean p=.8 | Mean p=.2 | Stage 1 IID successes | Stage 5 IID successes |
|---|---:|---:|---:|---:|---:|---:|
| 15 | 0 | 68.6% | 66.9% | 67.2% | 20/20 | 20/20 |
| 15 | .001 | 71.3% | 69.0% | 69.7% | 20/20 | 18/20 |
| 15 | .01 | 60.4% | 59.8% | 59.4% | 20/20 | 12/20 |
| 15 | .1 | 33.8% | 32.3% | 31.9% | 20/20 | 2/20 |
| 25 | 0 | 58.9% | 42.8% | 44.8% | 20/20 | 20/20 |
| 25 | .001 | 33.2% | 31.7% | 30.0% | 20/20 | 19/20 |
| 25 | .01 | 30.5% | 28.9% | 29.7% | 20/20 | 4/20 |
| 25 | .1 | 26.8% | 26.6% | 26.7% | 1/20 | 0/20 |

The mean columns use the independent 4,096-example final evaluation, pooled over both counters. Stage columns and curves are final-state accuracy after full autoregressive generation (1,024 sequences per stage per distribution; no teacher states). Stage 1 requires the full trace. Reduced IID–OOD gaps with near-chance IID performance do not imply robustness.

## Did the regularizer actually concentrate attention?

Training-window means over the last 500 updates of T=25, averaged across C3/C5 and seeds. Entropy is measured in nats, before attention dropout, after averaging the attention probabilities over heads. The q₀ column is at the fixed prompt-end position that queries the first retained state. No attention values were logged in the historical CE-only controls.

| λ | H, all queries | H at q₀ | Self mass, all queries | Self mass at q₀ |
|---|---:|---:|---:|---:|
| .001 | .103 | .476 | 12.8% | 64.8% |
| .01 | .015 | .101 | 13.0% | 49.9% |
| .1 | .0057 | .032 | 9.9% | 22.9% |

At T=25, λ=.01, the final training window of stage 1 had mean H of 1.066, .012, .003 and .008 nats in layers 1–4. All 20 runs still solved the stage, but only four solved stage 5. Thus very concentrated attention can coexist with successful full-trace generation and fail later. The strongest penalty did not simply put all mass on the diagonal. Neither the identities of attended keys nor the cumulative contribution of low-mass edges are determined by these logs. Query support changes with the stage; compare penalties at the same stage, not raw entropy across lengths in isolation.

## Reproduction and provenance

120 fresh runs (training commit [e795971](https://github.com/Tsili42/exp_to_imp/commit/e79597184b8b9d02ab277dad4c45a7312293c517)); all completed 50,000 updates, with a constant coefficient. The 40 zero-penalty runs are the `-Vbase` subset in [nextlat-untied4](../nextlat-untied4), trained with no NextLat. Same untied 4-layer decoder, left removal, 128 fresh uniform sequences per update, dropout .1, seed indices 42–51, and evaluation inputs. The archived controls also logged extra probes, not extra training. The compressed metrics in `metrics/` correspond to λ=.001 (`Ve001`), .01 (`Ve01`) and .1 (`Ve1`). Both jobs passed 41 tests including a row-wise gradient reference, GPU bf16, dropout consistency, then a full-width resume check and a mini-grid before production.

`python looped/report_attention_entropy.py` at the repo root regenerates the tables and figures. In `stage_eval.csv`, all attention and loss fields are averages over the last logged training window ending at each stage; IID/OOD fields are the separate stage-end generation evaluations. Missing control attention measurements are blank, not zeros. Per-run final metrics are provided for all five evaluation distributions.
