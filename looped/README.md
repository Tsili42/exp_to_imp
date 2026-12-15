# Does weight sharing preserve counter internalization?

A controlled extension of [Learning through Internalization, Fig. 2 and Appendix E](https://arxiv.org/html/2606.20937v2#A5). Apply one causal GPT-2-style block four times (`--arch tied --loops 4`) or four independent blocks (`--arch untied --loops 4`). All passes are active from the first update, gradients traverse all passes, and tokens/positions are embedded only once. There are no loop embeddings or external hints at inference. Same effective depth and width; **not** parameter matched. Residual output initialization uses the unrolled depth for both arms.

From the repo root, only PyTorch is required:

```sh
python -m unittest discover -s looped -p 'test_*.py' -v
bash looped/smoke.sh /tmp/looped-smoke
python -m looped.train --n 5 --T 15 --arch tied --loops 4 --seed 42 --out ./runs/C5-T15-tied-42
# Repeat with --arch untied and a separate --out. Resume by appending --resume
# to the same configuration if the output directory holds last.pt.
```

Defaults: 50,000 AdamW updates (LR 3e-4; betas 0.9,0.95; weight decay 0.01); 128 fresh sequences per update; embedding width 512, 128 heads, MLP width 2048; dropout 0.1. Left-removal stage k trains on `[x1 ... xT, q0, qk ... qT, EOS]` using shifted cross-entropy only on state and EOS targets. Data tokens are 0 through n-1; state tokens n through 2n-1; q0=n. Stages last equally many updates up to rounding (extra updates go to final stages). AdamW is reset at every transition. Training RNG for input sampling is independent of model initialization and evaluation, so tied and untied see identical training batches at matched seed. `--curriculum none` trains directly on qT, `cot` on the full trace. `--precision bf16` (default) uses autocast with FP32 master parameters; `fp32` disables autocast. This is a vectorized native-PyTorch GPT-2-style reimplementation, not bitwise replay of Hugging Face/upstream results.

Final evaluation is greedy from **symbols + q0 only** on 4,096 held-out sequences per distribution, using a common evaluation seed across arms. ID symbols are iid uniform. OOD symbols are iid Binomial(n-1, 0.8). `paper_acc` matches the upstream token-before-first-EOS rule; this can credit an immediate EOS when qT=q0. `strict_acc` instead requires the first two generated tokens to be the correct qT and EOS. `first_acc`, `mean_emitted_length` (includes EOS or decoding cap), and `eos_rate` distinguish wrong answers from unnecessarily long traces. Success in the paper is **strictly >95%** final ID `paper_acc`; report OOD and strict direct-answer scores separately. After each stage we record correctness of its first predicted state by true raw prefix sum. These are behavioral diagnostics, not proof of a learned mechanism.

`metrics.jsonl` and the latest atomic `last.pt` (model, optimizer and RNG states) are written to `--out`. Set `--stop-after` below `--steps` to interrupt without changing curriculum boundaries. Each `bash looped/run_wave.sh {a,b} OUTPUT_ROOT` uses five GPUs and launches only looped models. Wave A: C5 T15 left × seeds 42–44; C3 T15 left seed 42; C5 T15 direct seed 42. Wave B: the same C5 seeds at T25 with left removal and the remaining two C3 seeds. Use the published ordinary-transformer results as the baseline; the original submitted job grid is preserved in commit `de7af60`. Small-seed findings are exploratory; do not compare a three-seed percentage as though it were a precise estimate of the paper's 30-seed rate. This subset does not cover S3 or the full paper sweep.

[Completed looped pilot: per-seed results and stage histories](results/pilot/README.md).

### Recursive CoT, gradual left removal (Version B)

Select `--curriculum recursive-left` with `python -m looped.train`. For example, the following command is a configuration example, **not a reported experiment**:

```sh
python -m looped.train --n 3 --T 25 --arch tied --loops 4 --curriculum recursive-left \
    --stage-eval 4096 --bias-sweep --seed 42 --out ./runs/c3-t25-recursive-left-s42
```

- Split `[0,T)` recursively at the floor midpoint. Each internal node returns the residue of its own span, encoded as a state token `n + residue`. Execute shortest spans first, breaking equal-length ties left to right. Stage 1 has `T-1` returns. Each transition removes **one** non-root return and replaces it in its parent's arguments with its ordered operands. For example, with `T=8` the first four-symbol parent reads `[a,b]`, then `[x1,x2,b]`, then `[x1,x2,x3,x4]`. Stage logs specify every frame's half-open span and argument indices in `[symbols | active returns]` (zero-based).
- One batch contains `B` trees, not `B` node examples. Each surviving node is a separate causal batch row `[arguments, q0]` with positions starting at zero. Its query `q0=n` predicts the return. The root row additionally supplies its return to predict EOS. Only these targets contribute to mean CE; right padding is ignored and cannot be read by earlier positions. Parents **re-embed discrete token IDs** (teacher-forced during training); they never receive contextualized child states, global position IDs, or cached keys/values. This is isolation by separate contexts, not a sparse mask on the final query alone.
- For `T>=2` and `steps>=T`, use the usual `T` update slots, merging the last two into one direct-answer stage. At `T=25` and 50,000 steps this is 23 stages of 2,000 updates and a 4,000-update dense finish. Reset AdamW only at actual stage changes. Loop count is fixed. The final batch and greedy decode use the usual unconstrained `symbols, q0 → qT, EOS` task; no tree arguments are needed at inference.
- `--stage-eval N` evaluates whole greedy rollouts on uniform and p=.8 inputs. The driver schedules one full-vocabulary prediction per non-root node. A wrong state is passed on, not corrected; a non-state ends that tree as a failure. The root generates freely to EOS or the standard cap. `paper_acc` scores the final state before EOS (a root must emit an answer when there are child calls); `length_and_final_acc` also requires the scheduled length, `T-stage+1` including EOS. While child calls remain, `strict_acc` (direct-answer success) is necessarily zero; `recursive_strict_acc` scores correct qT then EOS at the root after the rollout, and `root_first_acc` replaces the flat `first_acc` diagnostic. An early child EOS counts toward `eos_rate` and emitted length but never earns answer credit. Standard final evaluation and `--bias-sweep` are unchanged. There is no flat prefix probe in this curriculum.
- Use `--final-sweep-only` if passing this flag through `run_queue.py --extra`, since the default queue requests left-prefix diagnostics. Position transfer, progressive depth, left-prefix diagnostics, attention-entropy regularization, NextLat and MoE are not supported for these local frames.
- The 160-run study uses `bash looped/run_recursive_left.sh FRESH_ROOT pilot` followed by `bash looped/run_recursive_left.sh FRESH_ROOT N T` on one worker for each counter N and horizon T. The four arms are U4 (four independent blocks) and L4, L10, L25 (one repeated block). Train 128 fresh uniform trees per update for 50,000 updates; log CE every 100 updates and at stage ends. Score 4,096 examples per law for both stage and final evaluation. No entropy penalty. `--short-row-attention` is a training-only kernel choice for local rows of length ≤12 and head dimension 4. It evaluates the same causal scaled dot products, row softmax, independent attention dropout and value sums explicitly with FP32 accumulation. It avoids the cost of fused CUDA tiles for thousands of very short rows. As with different SDPA kernels, rounding and the realized dropout masks need not be bit-identical. The 15/25-symbol direct stages and **all** generation use the original SDPA implementation.

### Recursive CoT, top-down removal

Use `--curriculum recursive-top-down` for either `--arch tied` or `--arch untied`. For example:

```sh
python -m looped.train --n 3 --T 25 --arch tied --loops 4 --curriculum recursive-top-down \
    --stage-eval 4096 --bias-sweep --seed 42 --out ./runs/c3-t25-top-down-s42
```

**Remove top-down, evaluate bottom-up.** Use the same floor-midpoint tree, state vocabulary, left-to-right argument order, isolated calls, token-mean CE, stage budgets, optimizer resets and greedy evaluation as `recursive-left`. Change which node disappears: visit non-root internal nodes in breadth-first order, left to right at each depth (including unequal spans). Removing one replaces its return in the root with its two operands. Every surviving non-root remains binary and supervised. The root remains supervised on the final state and EOS. At stage `k` there are `T-k` supervised returns including the root, and the root reads exactly `k+1` operands. The last stage `T-1` is the ordinary unassisted dense task. Only discrete IDs cross contexts: correct child returns in training, generated returns at evaluation.

At `T=8` let `a,b,c,d` be the four pair returns and `e,g` the two half returns. The root reads `[e,g] → [a,b,g] → [a,b,c,d] → [x1,x2,b,c,d] → … → [x1,…,x8]`. At `T=25` the final changes are (one-based inclusive span labels; q0 omitted):

| Stage | Still supervised before the root | Root operands | Count |
|---:|---|---|---:|
| 22 | 22:23, 24:25 | x1…x21, return 22:23, return 24:25 | 23 |
| 23 | 24:25 | x1…x23, return 24:25 | 24 |
| 24 | none | x1…x25 | 25 |

**Positions are a separate choice.** `--recursive-positions endpoint` (top-down default) keeps raw symbol `x_j` at zero-based ID `j-1` and any returned operand at the ID of its rightmost leaf. All q0 queries use ID `T`; the root answer fed back to predict EOS uses `T+1`. No gap tokens are inserted. For example `[e,g,q0]` uses `[3,7,8]`, then `[a,b,g,q0]` uses `[1,3,7,8]`. Training and greedy generation use the same mapping; the direct stage needs no custom IDs. `--recursive-positions local` starts positions at zero in each frame, as in the original `recursive-left` default. For an **order-only** comparison, specify the same position mode in both curricula. No positional embedding weights are copied.

Before the direct stage, top-down training runs the binary child rows and the longer root rows separately to avoid padding every child up to the root width. All supervised tokens enter a single mean CE; grouping can change rounding and dropout masks. With optional `--short-row-attention` and head dimension 4, child rows always qualify and the root qualifies through stage 9 (width `k+3`); evaluation always uses SDPA. Stage logs include `root_operands` and, in endpoint mode, the `prompt_position_ids` for each frame including q0. The selected mode is recorded and checked on resume.

When using `looped.run_queue`, pass `--final-sweep-only` and `--extra --curriculum recursive-top-down ...`. Use a **different output root per curriculum and position mode**: the queue skips completed directories and its default names do not encode either setting. The historical `run_recursive_left.sh` remains bottom-up only.

For the top-down endpoint study, run the preflight and then one queue per counter and length on separate workers, from the repository root:

```sh
bash looped/run_recursive_grid.sh recursive-top-down endpoint /tmp/top-down-pilot pilot
# Example production worker; repeat for (3,15), (5,15) and (5,25) with separate roots.
bash looped/run_recursive_grid.sh recursive-top-down endpoint /tmp/top-down-c3t25 3 25 2
```

Each worker runs 10 seeds (42–51) for U4 (four independent layers) and L4, L10 and L25 (one repeated block, fixed from the first update). All use 50,000 updates on 128 uniform trees per batch, ordinary CE, the short-row kernel, CE logging every 100 updates, 4,096 greedy examples per stage per law, and a separate final bias sweep. The previous `recursive-left` results used **local** positions, so this comparison changes both contraction order and positional alignment.

### Inductive internalization (T=25)

`--curriculum inductive` implements the paper's unpadded **linear composition** curriculum (Appendix E): at stride `k` the targets after the input and q0 are `q_k, q_2k, ..., q_(floor(T/k)*k), EOS`. Do not append q_T unless k divides T. Stage 1 supervises the full trace; stage 2 at T=25 ends at q24; stage 25 supervises only q25 then EOS. Four tied passes are active throughout. All other settings and evaluation seeds match the left-removal pilot.

```sh
# One H100 per seed; 2,000 updates per stride, 50,000 per run.
python -m looped.train --n 3 --T 25 --arch tied --loops 4 --curriculum inductive --seed 42 --out ./runs/c3-t25-inductive-s42
# Both C3 and C5, seeds 42–44, on six GPUs:
bash looped/run_wave.sh inductive ./runs/inductive
```

[Inductive T=25 results: all six seeds vs matched left removal](results/inductive-t25/README.md).

### Two-layer stack × four loops, left curriculum

`--layers-per-loop 2 --arch tied --loops 4` creates two independent transformer blocks A and B and reuses the same ordered pair four times. Tokens are embedded once; the final norm and LM head run after the eighth block application. All eight applications participate in backpropagation on every update. The default `--layers-per-loop 1` retains the original model. Residual initialization is scaled by effective depth (eight for 2×4).

```sh
# GPU preflight: order/sharing and gradient tests plus short save/resume training
bash looped/smoke_staged.sh /tmp/smoke-left2x4 left2x4
# Six GPUs: C3 and C5, T=25, left removal, seeds 42, 43, 44
bash looped/run_wave.sh left2x4 ./runs/left2x4
```

Compared with the archived 1×4 left runs, this matches the samples, seeds, stages and 50,000 optimizer updates but **not** parameter count or per-update compute.

[Two-layer × four-pass results vs the matched one-layer runs](results/left-2x4-t25/README.md).

[Training curves for all 18 looped T=25 runs (figures and printable PDF)](results/t25-curves/README.md).

### Measuring progressive OOD degradation (C3 and C5 at T=25)

`bash looped/run_ood.sh OUTPUT_ROOT` runs a paired comparison on six GPUs, C3 then C5. Each seed (42,43,44) has a uniform control and an intervention (`--train-distribution broad`); one block × four passes, left removal, 25 stages × 2,000 AdamW updates with batch size 128. Identical initializer and base uniform data streams within each pair. The broad arm keeps a row with probability .8, or replaces the **whole sequence** with iid Binomial(n−1,.35) or Binomial(n−1,.65) symbols with probabilities .1 and .1. The choice is made per sequence, not per token. Replacements, training, and evaluation use separate RNG streams; checkpoints save the auxiliary RNG. The extreme test parameters .2 and .8 are not training components. These are distribution shifts, not out-of-support symbols.

`--ood-diagnostics` runs three first-token probes after each left-removal stage k. All prompts contain the full 25 symbols plus q0 and no trace; the target is q_k. Evaluation examples are shared across arms/seeds within each counter and condition, not used for training.

* **Fixed sums.** At z = −2, −1, 0, +1, +2 uniform SDs, target raw sum `k(n−1)/2 + z sqrt(k(n²−1)/12)`. To avoid a one-label probe, choose the nearest feasible sum of **each residue**, balancing labels (counts differ by at most one). Uniformly sample ordered prefixes conditional on each exact sum using dynamic-programming completion counts and unranking. Suffixes remain uniform. Save actual sums and realized z by residue; skip infeasible target distances instead of silently clipping. At small k, integer rounding can make nominal conditions overlap.
* **Fixed expected drift.** Same Binomial prefix family as the usual OOD test, but choose p at each k to give the requested ±1 or ±2 uniform SD shift in the **mean**. Suffix remains uniform; infeasible p is skipped. This fixes standardized mean displacement, not the variance, support or shape. Fixed-sum and fixed-drift probes answer different questions.
* **Prefix/suffix intervention.** Starting from the same uniform reference inputs and biased draws at p=.2 and .8, replace only the first k symbols, only the last T−k, or both. Score q_k under the variant’s own labels. Only the suffix-only replacement guarantees identical prefix and label; its prediction-flip and paired right→wrong / wrong→right counts test dependence on an irrelevant suffix. At k=T suffix-only is exactly the reference by construction. Compare within stages; stage k changes the first target from q1 through q25.

Each cell uses 1,024 examples per stage, and 4,096 per final condition. Final greedy direct-answer test: require q25 immediately followed by EOS under uniform inputs and p=.2,.4,.6,.8 (also log the token-before-EOS rule). Uniform draws are not Binomial(n−1,.5). With only three training seeds, report each pair and keep outright uniform-task failures visible, not just mean performance.

### Recurrence-depth sweep (4, 10, 25 passes)

Run `bash looped/smoke_ood.sh FRESH_DIR PASSES` and then `bash looped/run_ood.sh OUTPUT_ROOT PASSES`, with `PASSES` in `4,10,25`. Each depth uses a separate output root and report. The model has one unique transformer block in every arm, and the full requested pass count is active from the first update. As in the other experiments the residual projection initialization uses `0.02 / sqrt(2 * effective_depth)`; this scale changes with the pass count. Parameter counts and update/data budgets are matched across depths, not FLOPs. All three depths run the same twelve C3/C5 left-curriculum arms and full diagnostic panel for a comparison without changing the measurement protocol.

[10-pass paired OOD study: final p sweep, fixed-distance probes and prefix/suffix perturbations](results/ood-breadth-t25-10/README.md).

[Four-pass paired OOD study: treatment/control, counterfactual prefix and suffix shifts, and fixed-distance probes](results/ood-breadth-t25/README.md).

[25-pass paired OOD study](results/ood-breadth-t25-25/README.md) · [Cross-depth comparison (4 vs 10 vs 25 passes, 36 runs)](results/ood-depth-comparison/README.md).

### Self-trained left removal

```bash
python -m looped.train --arch untied --loops 4 --curriculum left --self-train \
  --n 5 --T 25 --seed 42 --stage-eval 1024 --bias-sweep --log-every 100 \
  --out runs/self-C5-T25-s42
```

Stage 1 is unchanged: true full CoT. Before the first update of each stage
`k = 2..T`, the model at the end of `k-1` (eval, no dropout or gradients)
labels a new uniform dataset. It sees only the prompt `x, q0`. Greedy decode
`T-k+2` successive state tokens, including the one we will discard. Restrict the
**format**, not the answers: use the highest scoring state at each slot then
append EOS. Drop only the first generated state. If the teacher emitted `a b c`,
the student input is `x q0 b c` and the non-masked targets are `b c EOS`.
Wrong states remain in both inputs and labels. No filtering or gold correction.
At the final stage two generated states become one. The student continues with
its own weights and reset AdamW, using the data once. Keep the original 50,000
updates, batch size 128, T stages, prompt RNG grouping, dropout and dense CE.
Generation adds compute but no updates. A KV cache speeds up generation only;
BF16 rounding can differ near ties. Mid-stage resume restores the pre-generated
inputs, not a new teacher. The default without `--self-train` is unchanged.

`self_labels` audits each generated training set **after** construction:
counts of correct retained states, exact retained traces, and final error
modulo n by raw input sum (`final_offset_by_sum[sum][offset]`). `format_overrides`
counts prompts where unconstrained argmax would disagree with the prescribed
state/EOS grammar at least once. No audit statistic feeds into training.

Evaluation is always **unconstrained** full greedy generation from `x,q0`.
`stage_eval` and `bias_sweep` use the ordinary independent test panels;
`paper_acc` checks the last state before the first EOS. With `--stage-eval`,
`paired_offsets` also tracks the same separate held-out uniform and p=.8 prompts
across all stages (seeds 960000/960001). Entries are `(generated final state -
true final state) mod n`, or -1 if invalid or unterminated. This distinguishes
new errors from repeated errors on the same input. It does not establish their
cause. The ordinary `probe` is a first-state diagnostic, not final accuracy.

`bash looped/run_self_training.sh FRESH_ROOT both 25 3` queues seeds 42–51
for both counters at T=25 (replace with 15 for T=15). `L4` in queue file names
is a historical depth label; check `config.arch=untied` and `unique_blocks=4`.
Only compressed metrics are exported from the jobs, not model weights.
