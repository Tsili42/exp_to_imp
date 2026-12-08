# Training curves for all 18 looped T=25 runs

[Download all three figures as a vector PDF](t25-training-curves.pdf). Each panel shows all three seeds (42, 43, 44) without averaging. Rows are counters C3 and C5; columns are one block × 4 with left removal, one block × 4 with the inductive curriculum, and two blocks × 4 with left removal. No smoke runs, untied controls, or T=15 experiments are included.

### Training loss

![Training cross-entropy for six model/task combinations](loss.svg)

The log-scale y-axis is mean training cross-entropy on predictable state and EOS tokens. Each point is a window mean from the JSONL log: update 1, then updates 500, 1,000, …, 50,000. Vertical guides are 2,000-update stage boundaries. The target sequence changes at each boundary; even when the first required state is hard, predictions of the other retained tokens can keep the mean loss low.

### First-state accuracy on uniform inputs

![Uniform first-state probe accuracy over all 25 stages](uniform.svg)

### First-state accuracy on shifted inputs

![Shifted first-state probe accuracy over all 25 stages](shifted.svg)

After stage k, the probe tests whether the first generated token is the state after the first k input symbols, given the entire input and the initial state. It uses 1,024 fresh examples per distribution per stage. Shifted means iid Binomial(n−1, 0.8) input symbols; horizontal dashed lines show the uniform-guess reference 1/n. These are not curves of fixed final-answer accuracy over training. The 4,096-example final-state-plus-EOS test was recorded only at the end of each run.

**Reproduce.** Run `python looped/plot_t25.py` from the repository root. The standard-library script reads the archived [one-block left](../pilot), [one-block inductive](../inductive-t25), and [two-block left](../left-2x4-t25) JSONL files. No checkpoint, GPU, or new training run is needed.
