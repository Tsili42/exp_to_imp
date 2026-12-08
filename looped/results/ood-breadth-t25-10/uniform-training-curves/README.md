# Accuracy during left-removal training: 10 passes, T=25

![First-state accuracy by stage for C3 and C5 on uniform and shifted test inputs](accuracy.svg)

[Download vector PDF](accuracy.pdf) · [All 300 plotted values](points.csv) · [Final evaluations](../final.csv)

Only the six **uniform-trained** models are included; the shifted panels change the evaluation distribution only. Each curve is one seed (42, 43, or 44). At the end of each 2,000-update stage, the first predicted state from the unhinted prompt is compared with the stage target on 1,024 fresh examples. This is not a curve of `q25, EOS` accuracy at earlier stages; that metric was collected at the end of training on 4,096 examples per distribution. The right column uses iid Binomial(n−1, 0.8) symbols. Rebuild from the repo root with `python looped/plot_uniform10.py`.
