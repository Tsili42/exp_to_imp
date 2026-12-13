# CE + entropy of head-averaged causal attention

`--attention-entropy LAMBDA` (default `0`, off) adds a positive training penalty to cross-entropy. For each sample b, layer l and query i, first compute the ordinary pre-attention-dropout probability distribution over causal keys j separately in every head h. Then average the **probabilities** across heads:

```text
p[b,l,i,j] = mean_h softmax_j(Q[b,l,h,i] K[b,l,h,j]^T / sqrt(d_head) + causal_mask[i,j])
H[b,l,i] = -sum_{j <= i} p[b,l,i,j] log p[b,l,i,j]
loss = CE + lambda * mean_{b,l,i} H[b,l,i]
```

All unpadded query positions (including prompt positions) and the diagonal are included. Logs are natural; this is not the mean of the individual heads' entropies, a pooled batch distribution, a top-k penalty or a mask at inference. Zeros contribute zero. The regularizer uses a differentiable FP32 reconstruction from the same Q and K, with the original head-size scale on padded CUDA tensors. The standard SDPA value path, dropout draws and evaluation forward are unchanged. No extra parameters. Setting lambda to zero skips the auxiliary branch.

`train` events log `mean_ce`, `mean_total`, `mean_attention_entropy`, `layer_entropy` (one entry per layer), `mean_self_mass`, `q0_entropy`, and `q0_self_mass`. The last two examine the fixed query at the end of the prompt that predicts the first retained state under left removal. These are training-window statistics, not measures of accuracy. The number of valid keys varies by position and the sequence shortens over stages. Compare like stages; a declining entropy value alone does not establish more compositional reasoning.

## Prespecified grid

One non-looped GPT-style transformer with **four distinct blocks**, standard absolute positions, 512 channels, 128 heads, MLP 2048, dropout .1, uniform training, left removal. Batch 128, 50,000 updates split over T stages, AdamW 3e-4 reset at each removal. No position transfer, NextLat, extra normalization, MoE or injection. C3/C5 × T15/T25 × seeds 42–51 × lambda = 0.001, 0.01, 0.1, fixed throughout training (120 fresh runs). Adjacent log10 values are one unit apart. The 40 archived `-Vbase` runs in [nextlat-untied4](results/nextlat-untied4) supply the zero-penalty control, not the NextLat arm. These older logs did not record attention entropy.

From the repo root on an 8-GPU worker, use `bash looped/run_attention_entropy.sh OUTPUT_ROOT T` once per horizon with a fresh output root. In this runner `--arch untied --loops 4` creates four distinct layers, each executed once. Single-run example:

```sh
python -m looped.train --n 5 --T 25 --seed 42 --arch untied --loops 4 --curriculum left \
  --attention-entropy 0.01 --stage-eval 1024 --bias-sweep --out /tmp/c5-entropy-example
```

Stage-end accuracy scores the final state before the first EOS after full greedy generation from the symbols and q0 on 1,024 fresh uniform and p=.8 prompts per law. End-of-training evaluation uses 4,096 prompts each for uniform and iid Binomial(n−1,p), p=.2,.4,.6,.8. Report direct internalization (>95% q_T then EOS immediately) separately from final-state accuracy if they differ. No shifted inputs are used for training or checkpoint selection.

## Tied-depth follow-up: λ = 0.01

`bash looped/run_tied_attention_entropy.sh OUTPUT_ROOT N T` runs one counter and length on an 8-GPU worker. Use a fresh output directory for each of (3,15), (3,25), (5,15), (5,25). Each job trains seeds 42–51 at 4, 10 and 25 fixed applications of **one** shared block (120 new runs in total). Keep the original left curriculum, uniform data, dropout .1 and 50,000-update budget. Use the [fixed-depth autoregressive grid](results/seeds10-stage-eval) as the matched CE-only control for each depth.

The same unthresholded penalty applies from the first update. In the formula above, l indexes an application of the shared block: compute H(mean over heads) separately on each pass, then **average the entropies over passes**, not their attention distributions. `layer_entropy` now records one entry per pass. The coefficient is 0.01 at all depths; it is not multiplied by the number of passes. There is no extra normalization, position transfer, MoE, injection or latent loss. The cluster gates check that entropy gradients accumulate through the shared weights, that the 25-pass model saves/resumes, and that all three depths emit valid archives.
