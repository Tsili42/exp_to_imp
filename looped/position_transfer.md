# Retained state positions under left and right removal

`--position-transfer retained` (default `none`) transfers **learned absolute embedding rows** once at each unpadded `left` or `right` stage change. It never changes the symbol distribution, target trace, prompt, mask, loss, or decoder. Optimizer state resets as usual. This is a training intervention, not a stage hint or an extra input at inference.

With symbols in zero-based rows `0..T−1`, q₀ stays in row `T`. On entry to stage k ≥ 2 the position of q_T becomes `m = 2T−k+1`. The new row j takes the **current** value from old row j+1 (simultaneous copy):

| Curriculum | Retained trace at stage k | Destination rows j (inclusive) |
| --- | --- | --- |
| Left | q_k, …, q_T | T+1, …, m |
| Right | q₁, …, q_(T−k), q_T | m only |

For example when T=5, at the first change the left trace becomes q₂ q₃ q₄ q₅ (copy old rows 7–10 to 6–9); the right trace becomes q₁ q₂ q₃ q₅ (copy row 10 to 9). On both sides the last change copies T+2 to T+1. The model predicts each state at the **preceding** position. On the right only q_T's embedding moves, which affects the EOS decision; it cannot directly alter the q_T logits for the same new prefix before any gradient step. Moving the preceding query as well would be a different intervention.

For valid retained positions this realizes the same mapping as skipping deleted position IDs, with learned absolute embeddings and a fresh optimizer each stage. It is not a claim about generated tokens beyond the intended trace. [Deng, Choi & Shieber, Appendix C, “Keeping position IDs”](https://arxiv.org/html/2405.14838v1#A3) report testing the ID version, finding more stable training but similar performance, and omitting it from the main experiments. [Tsilivis et al., Appendix E](https://arxiv.org/html/2606.20937v2#A5) discuss the changing position on right removal. The [upstream unpadded baseline](https://github.com/Tsili42/exp_to_imp/blob/deca990ae6ef7a3a738f0e6679733119a305910e/exp_to_imp_transformer_full_context.py#L205-L274) uses ordinary input IDs and resets AdamW, not this row transfer.

## Protocol

From the repo root, `bash looped/run_position_transfer.sh OUTPUT_ROOT T` launches one horizon (15 or 25). `--arch untied --loops 4` in the shared driver constructs **four distinct blocks**; each executes once. Train from scratch on C3 and C5 (seeds 42–51) with the standard 50,000 updates × 128 uniform sequences, dropout 0.1 and no auxiliary loss. Per horizon: 20 left transfer + 20 right transfer + 20 plain right controls. Reuse the 20 [untied, unmodified left controls](results/nextlat-untied4) per horizon (suffix `-Vbase`, not the NextLat treatment). No shifted samples enter training.

Every stage ends with greedy generation from symbols and q₀ on 1,024 examples per law (uniform, p=.8); final tests use 4,096 per law (uniform and p=.2,.4,.6,.8). `paper_acc` checks the final state before first EOS, `strict_acc` requires q_T then EOS immediately. `--switch-eval 128` records a paired IID comparison immediately before and after the embedding copy on the same prompts, with no intervening training. `length_rate` measures the fraction that emit EOS at the intended **new** length T−k+2; `length_and_final_acc` also requires the right final state, using all sequences as denominator. No length is forced.
