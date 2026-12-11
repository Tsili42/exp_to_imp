# Shared between-pass RMSNorm (`--loop-norm rms`)

One RMSNorm (learned per-channel gain, init 1), shared by all passes, applied per token to the block output only when
another pass follows (L−1 times; never after the last pass). Block pre-norms, ln_f and readout unchanged. Trained from
scratch. Dropout 0.1, no injection, dense MLP, uniform training, left removal. 120 fresh runs, commit dfa23ef.

ID success (>95% strict) out of 10, plain (`../seeds10`) → loop norm:

| Cell | 4 passes | 10 passes | 25 passes |
|---|---|---|---|
| C3 T15 | 9 → 3 | 7 → 0 | 3 → 0 |
| C5 T15 | 10 → 3 | 4 → 0 | 8 → 0 |
| C3 T25 | 5 → 0 | 2 → 0 | 3 → 0 |
| C5 T25 | 1 → 0 | 0 → 0 | 0 → 0 |
| pooled /40 | 25 → 6 | 13 → 0 | 14 → 0 |

At 10 and 25 passes no run learns even stage 1 (full trace): stage-1 training CE stays at 1.3–1.5 (plain: ~1e-3) and the
first-state probe is at chance. At 4 passes stage 1 is learned (CE ~2–3e-4) but runs collapse mid-curriculum more often
(median stage 7). p = .8 among ID-solved: 5/6 (all T15, 4 passes).
