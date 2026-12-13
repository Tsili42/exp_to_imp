# Recursive left removal: from isolated subtree answers to a direct prediction

**The models could generate accurate answers with the tree still in use, but almost never retained that ability after the final child was removed.** On C3, the recursive curriculum produced one IID success at T=15 and one at T=25. On C5 it produced one at T=15 and none at T=25. No recursive model passed the p=.8 threshold at either length. Increasing the number of shared passes did not fix the final transition.

Open either standalone HTML file in a browser (download it from GitHub first). Choose a length and model, switch between recursive and ordinary left removal, show 0–10 individual seeds, or select the exact seeds. The ten-seed mean is independent of the selection. The stage slider shows the actual root operands as well as the widest node. Hover a seed number to highlight it. These files need no network access.

| Counter | Interactive curves | Summary | Individual final runs | Stage means | Individual stages |
|---|---|---|---|---|---|
| C3 | [HTML](C3-curves.html) | [CSV](C3-summary.csv) | [CSV](C3-final.csv) | [CSV](C3-stage-means.csv) | [CSV](C3-stages.csv) |
| C5 | [HTML](C5-curves.html) | [CSV](C5-summary.csv) | [CSV](C5-final.csv) | [CSV](C5-stage-means.csv) | [CSV](C5-stages.csv) |

## Final evaluation

Counts are **IID / p=.8 / p=.2**, out of **10** seeds per cell. Success requires strictly more than 95% on 4,096 prompts per distribution. We score the state before the first EOS after full greedy decoding. At the end of training, the stricter criterion (q_T immediately followed by EOS, no trace) gives identical threshold decisions for every run and all five input laws, though scores are recorded separately. Means below use the final-state metric. U4 means four independent layers; L4, L10 and L25 mean one shared layer applied 4, 10 and 25 times from the first update.

### C3

| T | Model | Ordinary left | Recursive left | Recursive mean IID / p=.8 / p=.2 |
|---:|:---|---:|---:|---:|
| 15 | U4 | 3 / 2 / 2 | 0 / 0 / 0 | 33.3% / 33.4% / 33.0% |
| 15 | L4 | 10 / 10 / 10 | 1 / 0 / 1 | 39.7% / 38.9% / 39.4% |
| 15 | L10 | 6 / 4 / 6 | 0 / 0 / 0 | 33.5% / 33.4% / 33.5% |
| 15 | L25 | 6 / 4 / 4 | 0 / 0 / 0 | 33.3% / 33.2% / 33.5% |
| 25 | U4 | 5 / 0 / 0 | 1 / 0 / 0 | 39.7% / 34.4% / 34.6% |
| 25 | L4 | 6 / 0 / 0 | 0 / 0 / 0 | 33.2% / 33.4% / 33.2% |
| 25 | L10 | 2 / 0 / 0 | 0 / 0 / 0 | 33.4% / 33.3% / 33.3% |
| 25 | L25 | 2 / 0 / 0 | 0 / 0 / 0 | 33.2% / 33.3% / 33.4% |

### C5

| T | Model | Ordinary left | Recursive left | Recursive mean IID / p=.8 / p=.2 |
|---:|:---|---:|---:|---:|
| 15 | U4 | 8 / 7 / 7 | 0 / 0 / 0 | 19.9% / 20.0% / 20.2% |
| 15 | L4 | 7 / 5 / 5 | 1 / 0 / 0 | 27.9% / 25.5% / 26.9% |
| 15 | L10 | 6 / 6 / 3 | 0 / 0 / 0 | 19.8% / 20.1% / 20.0% |
| 15 | L25 | 5 / 2 / 3 | 0 / 0 / 0 | 20.1% / 20.0% / 19.9% |
| 25 | U4 | 4 / 0 / 0 | 0 / 0 / 0 | 20.2% / 19.9% / 19.9% |
| 25 | L4 | 3 / 0 / 0 | 0 / 0 / 0 | 20.2% / 19.7% / 19.9% |
| 25 | L10 | 0 / 0 / 0 | 0 / 0 / 0 | 20.1% / 20.0% / 20.1% |
| 25 | L25 | 0 / 0 / 0 | 0 / 0 / 0 | 20.1% / 19.9% / 20.1% |

## Where the curriculum breaks

One contraction removes one discrete return, not necessarily one unit of computational difficulty. These are **stage-end** numbers of runs above 95% final-state accuracy, out of 40 per counter and stage (10 per architecture). They use 4,096 greedy rollouts per law, including generated children. They do not require every intermediate token to be correct. Final evaluation above uses an independent sample.

| T | Stage | Largest number of operands in one node | Root reads | C3 IID / p=.8 | C5 IID / p=.8 |
|---:|---:|---:|:---|---:|---:|
| 15 | 13 | 8 | 7 symbols + return for 8:15 | 40 / 40 | 40 / 40 |
| 15 | 14 | 15 | 15 symbols | 1 / 0 | 1 / 0 |
| 25 | 19 | 7 | 2 returns | 40 / 40 | 40 / 40 |
| 25 | 20 | 12 | 2 returns | 2 / 1 | 6 / 3 |
| 25 | 23 | 13 | 12 symbols + return for 13:25 | 27 / 10 | 19 / 13 |
| 25 | 24 | 25 | 25 symbols | 1 / 0 | 0 / 0 |

- **T=15:** The root at stage 13 receives seven raw symbols and a single state for the remaining eight. Removing that state forces the root to read all fifteen symbols. Mean IID stage accuracy fell from 99.99% to 34.94% on C3 and from 99.90% to 21.91% on C5. The final direct stage ran for 6,668 updates.
- **T=25:** The first substantial failure occurred at stage 20. The root still receives two answers, but a child now has to handle 12 raw symbols. There is genuine recovery: 25 C3 runs and 13 C5 runs that did not clear the IID threshold at stage 20 did so at stage 23. At the final jump from 13 to 25 root operands, 26 of the 27 C3 and all 19 of the C5 penultimate IID successes fell below threshold. The final direct stage ran for 4,000 updates. The T=25 L4 C3 trajectory is an instructive example: 10 → 0 → 10 → 0 IID successes at stages 19, 20, 23, 24. At stage 23 only 1/10 passed p=.8 even though 10/10 passed IID.
- **Cross-entropy:** At T=25 stage 20, five returns plus EOS are supervised per tree. The median last-window CE was .1854 nats for C3 and .2725 for C5, close to log(n)/6 (.1831 and .2682), the loss if a single return is uniform while all other targets are solved. The final medians (.5502 and .8060) were near log(n)/2, as expected for one uniform answer and an easy EOS. These are aggregate loss signatures, not direct measurements of which node failed.

The jumps in local input length are a plausible explanation, not a causal result. Local positions start at zero. The root's final query position, 15 or 25, has never been used in training before the last transition. Several other position embeddings are also used for the first time. The comparison with ordinary left removal changes the decomposition, supervision, positions and time spent in the direct stage, not just an attention mask. In particular, a model trained to combine two generated states need not learn to reconstruct either one inside a single unsegmented context. The scarcity of IID successes does not permit a strong claim about OOD generalization **conditional on learning the task**. The ten seeds per architecture, not individual evaluation prompts, are the replications.

## Protocol and provenance

- [Recursive implementation](../../recursive.py) · [training code at 0c997bd](https://github.com/Tsili42/exp_to_imp/commit/0c997bdf7960fad709111d34588e815f3295f4fc) · [cluster runner](../../run_recursive_left.sh) · [verified archives](metrics/). 160 fresh recursive runs, seeds 42–51. One batch contains 128 fresh uniform trees. All models use 50,000 updates, width 512, 128 heads, 2048-wide MLP, dropout .1, AdamW at .0003 with stage resets, bf16. Standard CE only; no entropy term, injection, shifted training or auxiliary losses. There are T−1 stages, merging the final two update slots without an extra reset. The grid is update-matched, not compute-matched.
- Each internal node has its own causal context. Child IDs are teacher-forced for training and generated at evaluation; only a discrete state can pass between contexts. A wrong valid answer propagates, and an invalid child return fails that tree. At the end, all symbols and q₀ are presented to the standard dense decoder, with no tree. IID is uniform over symbols, shifted inputs use independent Binomial(n−1,p) symbols at p=.2, .4, .6 and .8. Stage evaluations use uniform and .8 only.
- The historical CE-only controls come from [ordinary tied](../seeds10-stage-eval) and the `-Vbase` files in [ordinary untied](../nextlat-untied4) with no NextLat. The architecture, hyperparameters, seed IDs and final evaluation inputs match. Historical stage evaluations used 1,024 examples per law; the same final 4,096-example protocol was used in both arms. Compare stages by update number, not by assuming they supervise the same intermediate answers. The plots do not use first-token probes.
- `--short-row-attention` explicitly computes per-head causal dot products, softmax, dropout and value sums for recursive training rows of padded length ≤12 to avoid costly fused CUDA tiles. This passed forward, gradient and dropout tests, but rounding and random masks need not match the fused kernel. The training kernel switches to standard SDPA at stage 14 for T=15 and stage 20 for T=25. This co-occurs with some drops and was not separately ablated; the final T=25 drop at stage 24 does **not** involve a kernel switch. All generation uses standard SDPA.
- Before production the cluster ran 54 tests, a full-size 25-pass pause/resume and a short mixed queue with 16 verified archives. An earlier pilot stopped because the wrapper checked the stage field on a pause event rather than a training event, fixed before launch. Each production log was checked against its cluster SHA-256, architecture, number of stages, schedule and evaluation records. No production queues failed.
- `python looped/report_recursive_left.py` regenerates the standalone figures and CSVs using only archived metrics. The plots show all logged CE windows (100 updates on recursive, 500 on ordinary, plus stage ends and the first step). Loss for visualization is stored as log10 CE rounded to .001 and plotted with a 10⁻⁷ floor. Use the raw logs for full precision. Empty historical fields indicate missing measurements, not zeros.
