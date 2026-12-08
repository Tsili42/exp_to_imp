# Inductive vs left-removal internalization at T=25

One block, four tied passes throughout. Stage k of the inductive curriculum retains q_k, q_(2k), …, q_(floor(25/k)*k) after the prompt. In the final stage the model must emit q25 without any trace. Each run used 50,000 updates, 2,000 per stage.

Percent correct direct answers (q25 immediately followed by EOS) on 4,096 test sequences per distribution. ID is iid uniform; shifted symbols are iid Binomial(n−1, 0.8). The same evaluation draws, architecture, training seeds, batch size and update budget were used for [left removal](../pilot/README.md). Intermediate trace length and hence the number of supervised state tokens per update differ by design.

| Counter | Seed | Left ID | Left shifted | Inductive ID | Inductive shifted |
|---|---:|---:|---:|---:|---:|
| C3 | 42 | 99.15% | 60.13% | 32.76% | 33.74% |
| C3 | 43 | 32.76% | 33.74% | 33.42% | 33.13% |
| C3 | 44 | 99.39% | 63.13% | 33.42% | 33.13% |
| C5 | 42 | 99.46% | 73.07% | 20.68% | 19.78% |
| C5 | 43 | 20.02% | 19.56% | 19.14% | 20.48% |
| C5 | 44 | 99.66% | 44.31% | 19.14% | 20.48% |

None of the six inductive runs exceeded 95% on either distribution. Left removal exceeded 95% on uniform inputs in 2/3 seeds for each counter, but in 0/3 on shifted inputs. Paper accuracy and strict direct-answer accuracy agreed for all six inductive runs.

**Where the runs lost accuracy.** After each stage k, we evaluated the first predicted state q_k on 1,024 fresh uniform sequences, without providing any state other than q0. The first stage below 95% was 20, 10, 7 for C3 seeds 42, 43, 44, respectively, and 5, 9, 11 for C5. No run recovered above 95% at a later stage. For example, C3 seed 42 went from 99.32% at stage 19 to 32.81% at stage 20. These probes describe when failure appeared, not its cause.

The update budget is matched, not the number of intermediate state targets: summing over one sequence at each of the 25 stages gives 87 state targets for inductive and 325 for left removal, excluding EOS.

Production job `d0589f2a-27c9-4e15-9fd7-230bfdc57656`; training commit `72ba08ce9429941ad6bddef2d1c1a9a380fa90ce`. [Exact final metrics](final.csv), including token-before-EOS paper accuracy, strict accuracy, output length and EOS rate. Each JSONL also records training losses and first-state probes. Three seeds per task are a pilot, not a precise estimate of success probability.
