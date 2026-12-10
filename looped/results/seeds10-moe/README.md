# Top-1 mixture of experts in place of the dense MLP (4 passes)

`--experts E`: Switch-style top-1 routing, each expert dense-sized (512→2048→512), so activated parameters per token equal
the dense MLP (+ router, 512·E). Expert output scaled by its router probability; load-balancing loss 0.01; no capacity
limit. No input injection, dropout 0.1, uniform training, left removal, 4 passes, seeds 42–51, commit 79d20b6.

ID success out of 10 (dense column from `../seeds10`):

| Cell | dense | E=2 | E=4 | E=8 | E=16 |
|---|---|---|---|---|---|
| C3 T15 | 9 | 9 | 7 | 4 | 2 |
| C5 T15 | 10 | 4 | 7 | 4 | 3 |
| C3 T25 | 5 | 5 | 3 | 0 | 0 |
| C5 T25 | 1 | 2 | 1 | 0 | 1 |
| pooled /40 | 25 | 20 | 18 | 8 | 6 |

Fisher vs dense: E=2 p = 0.37, E=4 p = 0.18, E=8 and E=16 p < 0.001. p = .8 among ID-solved at T15: dense 13/19,
E=2 7/13, E=4 12/14, E=8 4/8, E=16 2/5; T25: 0 everywhere. Token load is balanced at the end of training for all E
(max share ≈ 1/E). Router confidence (gate value) was not logged; with near-uniform routing, the probability gate
scales the MLP output by ≈ 1/E, a confound for large E.
