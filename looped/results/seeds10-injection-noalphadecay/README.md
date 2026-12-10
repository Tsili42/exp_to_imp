# Input injection without weight decay on α

Same as `../seeds10-injection` (h + α·x0 before passes 2..L, α init 0, dropout 0.1, uniform training) except
`--inject-alpha-decay 0` (all other parameters keep weight decay 0.01). 120 fresh runs, commit d6e1de8.

Pooled ID success (4/10/25 passes, of 40 each): 20/12/16 (48/120) vs 23/12/19 (54/120) with decay on α (p = 0.51).
p = .8 among ID-solved: T15 22/34 (vs 27/38); T25 0/14 (vs 0/16).
α trajectories are essentially unchanged: median final α +0.097 (vs +0.096); failed runs still stop growing α after collapse
(median change −0.002 vs −0.003). Per-cell table in `summary.csv`.
