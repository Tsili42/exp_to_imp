# NextLat (arXiv:2511.05963) on the counter tasks, untied 4-layer transformer (no looping)

Model: GPT-2-style, 4 untied layers, width 512, 128 heads, MLP 2048, dropout 0.1; left removal, uniform training,
50k updates, AdamW 3e-4 reset each stage. NextLat (`looped/nextlat.py`, commit 61ba055): h = pre-logit state (after
ln_f); dynamics h_hat_{t+1} = h_t + MLP3(LN([h_t; wte(x_{t+1})])), hidden 1024; loss CE + λh·SmoothL1(h_hat, sg h)
(all positions) + λKL·KL(p(sg h) || p_frozen(h_hat)) (token-loss positions), d-step rollout.

Search (`search/`, C3/C5 T25, seeds 1001–1008, ID success out of runs): base 6/16, λh=1 λKL=0.1 6/16, λh=1 λKL=1 d=2 3/8,
λh=0.3 λKL=0.1 2/8, λh=1 λKL=0.1 d=4 2/8, λh=1 λKL=1 d=4 2/8, λh=2 λKL=1 2/8, λh=1 λKL=0 2/8, λh=1 λKL=0.01 1/8,
λh=1 λKL=0.1 d=2 0/8, λh=1 λKL=1 0/8. Chosen: λh=1, λKL=0.1, d=1.

Final (`metrics/`, seeds 42–51, `--stage-eval 1024`); strict success (>95%) out of 10, base → NextLat:

| Cell | uniform | p = .8 | p = .2 and .8 | mean uniform / p = .8 |
|---|---|---|---|---|
| C3 T15 | 3 → 4 | 2 → 4 | 1 → 4 | 0.53/0.52 → 0.60/0.60 |
| C5 T15 | 8 → 7 | 7 → 6 | 7 → 3 | 0.84/0.81 → 0.76/0.72 |
| C3 T25 | 5 → 4 | 0 → 0 | 0 → 0 | 0.66/0.50 → 0.60/0.54 |
| C5 T25 | 4 → 2 | 0 → 0 | 0 → 0 | 0.52/0.36 → 0.36/0.31 |
| pooled | 20/40 → 17/40 (Fisher p = 0.65) | | | |

p = .8 among ID-solved: 9/20 → 10/17 (T15 9/11 → 10/11; T25 0/9 → 0/6). Failure mode unchanged (collapse to chance
mid-curriculum, median stage 9–10). `curves.png`: per-stage autoregressive final-state accuracy.
