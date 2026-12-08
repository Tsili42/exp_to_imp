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
