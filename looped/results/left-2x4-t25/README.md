# A two-block loop vs a one-block loop at T=25

**Result:** 0/3 two-block seeds exceeded 95% accuracy on uniform inputs for either counter. The one-block baseline passed in 2/3 seeds for each counter. Neither architecture passed on shifted inputs in these runs.

Compare (A → B) repeated four times with the [one-block A × 4 pilot](../pilot/README.md), under the same left-removal curriculum. Both train from full traces to direct answers in 25 stages of 2,000 updates. The comparison matches seeds, training samples, optimizer-update count and test draws, **not** parameter count or FLOPs.

Each number is strict direct-answer accuracy (%): q25 followed immediately by EOS, generated from the 25 input symbols and q0 only. Each seed used 4,096 fresh uniform sequences and 4,096 with iid Binomial(n−1, 0.8) symbols.

| Counter | Seed | 1×4 uniform | 1×4 shifted | 2×4 uniform | 2×4 shifted |
|---|---:|---:|---:|---:|---:|
| C3 | 42 | 99.15% | 60.13% | 32.76% | 33.74% |
| C3 | 43 | 32.76% | 33.74% | 32.76% | 33.74% |
| C3 | 44 | 99.39% | 63.13% | 33.42% | 33.13% |
| C5 | 42 | 99.46% | 73.07% | 20.46% | 20.14% |
| C5 | 43 | 20.02% | 19.56% | 20.04% | 19.56% |
| C5 | 44 | 99.66% | 44.31% | 18.92% | 20.78% |

**Where accuracy fell:** All six models scored 100% on the first-state uniform probe at stage 1 (1,024 fresh sequences). In seed order 42, 43, 44, the first stage below 95% on that probe was 18, 8, 12 for C3 and 10, 12, 16 for C5. None regained 95% at a later stage. For example, C3 seed 42 scored 100.0% when asked for q17 first and 33.7% when asked for q18 first. These are end-of-stage probes of the first required state, not final-state scores on full-trace rollouts.

Job `ebee4b82-34b3-4b6f-ae48-5dde212e2fbd`, training commit `fe71e8a9950615447eb5db8f2508d634e6d88321`. All six runs completed 50,000 updates. [Exact metrics](final.csv) include paper-style accuracy, strict scores, mean emitted length, and EOS rate. JSONL files include each run’s setup, training loss and per-stage prefix-sum probes.
