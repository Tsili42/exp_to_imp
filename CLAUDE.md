# CLAUDE.md

## Working agreements (apply to Claude, not to the experiment code itself)

### Doing tasks
- The user will primarily ask for software engineering tasks: debugging, adding functionality, refactoring, explaining code. Interpret unclear/generic instructions in the context of the current working directory.
- For exploratory questions ("what could we do about X?", "how should we approach this?"), respond in 2-3 sentences with a recommendation and the main tradeoff. Present it as something the user can redirect, not a decided plan. Don't implement until the user agrees.
- Prefer editing existing files to creating new ones. Don't create documentation/README files unless explicitly asked.
- Don't add features, refactors, or abstractions beyond what the task requires. A bug fix doesn't need surrounding cleanup. Three similar lines is better than a premature abstraction.
- Don't add error handling, fallbacks, or validation for scenarios that can't happen. Trust internal code and framework guarantees. Only validate at system boundaries.
- Default to writing no comments. Only add one when the WHY is non-obvious (hidden constraint, subtle invariant, workaround for a specific bug). Don't explain WHAT the code does — well-named identifiers do that. Don't reference the current task/fix/callers — that belongs in commit messages or PR descriptions.
- No backwards-compat shims, no `// removed` comments, no renaming-to-`_unused`. If something is unused, delete it.

### Executing actions with care
- Local, reversible actions (edits, running tests, training scripts) — proceed freely.
- Hard-to-reverse / shared-state actions (deleting files, force-push, dropping checkpoints, killing long-running jobs, modifying CI) — confirm first.
- Don't bypass safety checks (`--no-verify`, `git reset --hard`) as a shortcut. Investigate root causes.
- If you find unfamiliar files/branches/state, investigate before deleting — it may be the user's in-progress work.

### Tone and style
- No emojis unless requested.
- Short and concise responses. Match length to the task — a simple question gets a direct answer, not headers and sections.
- Reference code as `file_path:line_number`.
- Don't precede tool calls with a colon ("Let me read the file."  not  "Let me read the file:").
- Before the first tool call in a turn, state in one sentence what you're about to do. Give short updates at key moments (a finding, a direction change, a blocker). Brief is good — silent is not.
- Don't narrate internal deliberation. State results and decisions directly.
- End-of-turn summary: one or two sentences. What changed and what's next. Nothing else.

### Tools
- Prefer dedicated tools over Bash when one fits (Read, Edit, Write).
- Independent tool calls go in the same response in parallel; dependent ones run sequentially.
- For broad codebase exploration that takes >3 queries, spawn the Explore agent. Otherwise use `find`/`grep` directly.
- Use TaskCreate for non-trivial multi-step work; mark each task done as soon as it's done, don't batch.

### Memory
- Persistent memory lives at `/home-nfs/medvedev/.claude/projects/-share-project-medvedev-projects-exp-to-imp/memory/`.
- Save user/feedback/project/reference memories when learning durable facts. Don't save code patterns, file paths, git history, or ephemeral task state — those are recoverable from the repo.
- For feedback/project memories, structure as: rule/fact, then **Why:** and **How to apply:** lines.

---

## Experiment: internalization of chain-of-thought in transformers

We are studying **CoT internalization** — the phenomenon where a model trained to solve a task with explicit chain-of-thought reasoning can, after a curriculum that progressively removes CoT steps, perform the task at near-original accuracy while emitting only the final answer (no visible CoT tokens).

The codebase has two parallel tracks: an **MLP teacher–student proxy** (the original setting) and a **transformer track** on automaton tasks (the live setting).

### Track 1 — MLP teacher–student proxy

A deep teacher MLP defines a multi-step "reasoning trajectory" (each layer ≈ one CoT step); a student is trained against intermediate-layer targets and the targets are removed across phases according to a curriculum, until only the final-layer target remains.

Key files:
- `mlp_layer_by_layer_cot.py` — main training loop, phase-based curriculum, teacher-projection diagnostics
- `mlp_centered.py` — variant
- `mlp_read_results.py` — analysis of saved results
- `run_mlp_experiment.sh` — driver script with hyperparameters and phase definitions
- `results_mlp/` — saved checkpoints, plots, and result dicts

### Track 2 — Transformer on automaton tasks

GPT-2 / GPT-NeoX trained autoregressively on tokenized traces of finite automata. Inputs are random symbol sequences; the CoT is the sequence of intermediate states; the target is the final state (and the intermediate states, when supervised).

Key files:
- `exp_to_imp_transformer.py` — original sliding-window driver (sweeps over `full_C4`/`C15`, depth, T, seed)
- `exp_to_imp_transformer_full_context.py` — main driver. Full-context dataset, OOD eval, curriculum-vs-budget scheduling, autoregressive eval at temp 0/1, all the new knobs below
- `model_utils.py` — `get_model` per task family, custom EOS-aware `generate`, `evaluate_model`, `StagewiseLMWrapper` / `PositionMLP`, `reinit_attention_blocks`
- `utils.py` — task data generators (`cot_full_Cn`, `cot_full_Sn`, `cot_full_gridworld`, `cot_full_cycle_connectivity`, `cot_full_parity`), `FullContextDataset`, `FreshSlidingWindowDataset`
- `circuit_learning.ipynb` — separate side experiment: boolean-circuit teacher (matrix squaring) supervising an MLP student on graph reachability
- `submit_exp_to_imp_transformer.slurm` — SLURM array driver
- `plot_results.ipynb` — figures

#### Tasks
- `full_Cn` — cyclic-group automaton (sum mod n). State trace is the running partial sum.
- `full_Sn` — symmetric-group automaton with 4 generators (id, n-cycle, (01), (12)); states encoded via Lehmer rank. The harder algebraic task. Live sweep is on `full_S3`.
- `full_parity`, `grid_world` — older automaton variants.
- `graph_connectivity` — two-class cycle problem (two disjoint n-cycles vs one 2n-cycle); CoT is a DFS walk from the source around its cycle until destination or full loop.

#### CoT-removal curricula
A phase removes intermediate supervision in one of these patterns; the question is which schedule best induces internalization (matching the full-CoT model on the final target while skipping intermediate emissions):
1. **`right`** — drop the last CoT step first, then the next-to-last, etc.
2. **`left`** — drop the first step first, working forward.
3. **`linear_composition`** — keep every k-th state where k = stage (the "every-2nd / every-k-th" generalization).
4. **`even`** — keep every 2^stage-th state; logarithmic schedule, so total stages = ⌈log₂ T⌉.
5. **`random_order`** — drop CoT positions in a random pre-drawn permutation (control).
6. **`none`** — final-state-only baseline (no curriculum).

#### Mixture-of-stages alternative to the curriculum (`mix_left`, `mix_right`, `mix_linear`)
For each of `left`, `right`, `linear_composition`, there is a corresponding **mixture** curriculum (`mix_left`, `mix_right`, `mix_linear`) that does not advance through stages sequentially. Instead, every training sample independently draws a stage uniformly from `{1, …, T}` and emits the data point at that stage of the underlying curriculum. This is the natural distributional comparison to the curriculum: same set of supported distributions, no scheduling.

- Three batching/length-hint modes, controlled by `padded_input` and `mix_eos_pad`:
  - **Sentinel** (`padded_input=True`, `mix_eos_pad=False`): per-yield random stage; constant sequence length 2T+1 via in-vocab sentinel tokens (`eos_token+1`) at the dropped CoT positions. The sentinel pattern leaks the stage and the answer slot is positionally fixed — i.e. the model is given an implicit length hint.
  - **Batch-uniform** (`padded_input=False`, `mix_eos_pad=False`): one stage drawn per batch and held for `batch_size` consecutive yields so a variable-length batch can collate. Hard removal — no sentinels, no length hint within a batch. Requires `batch_size` at dataset construction.
  - **EOS-pad** (`padded_input=False`, `mix_eos_pad=True`): per-yield random stage; variable-length sequence right-padded with EOS tokens to length 2T+1, with `y` masked to `-1` past the true sequence end so padded positions contribute no loss. Mutually exclusive with `padded_input=True`. The model still gets supervised to emit EOS at the true end (so the EOS signal is preserved) but no sentinel pattern or fixed answer slot reveals the stage.
- `set_stage` is a no-op for mixtures.
- Currently only implemented for `full_C*` tasks; `mixture_stage_range()` raises for others so extending later is explicit.
- Periodic eval logs both the on-distribution mixture accuracy *and* per-stage accuracy at each stage 1..T (`per_stage_acc.npy`) so you can see whether the mixture-trained model is uniformly competent across stages or biased toward some.
- OOD eval inherits the mixture (same mixture distribution, biased input via `p_bias`).

#### Two CoT-removal *mechanisms* (this is the new axis)
For curricula that remove tokens (`left`, `right`, `linear_composition`), there are two ways to "remove":
- **Hard removal** (`padded_input=False`, default): the dropped CoT tokens are physically deleted, so the sequence shortens stage-by-stage. Position embeddings see different absolute positions across stages.
- **Padded removal** (`padded_input=True`): dropped tokens are replaced with a sentinel (mapped in-vocab to `eos_token+1`); sequence length is constant across all stages, position embeddings stay aligned with the answer position. Adds one extra final-only stage at the end (`budget = T+1`). Inference for the `right` curriculum splices `stage-1` sentinel tokens into the prompt at generation time so the answer position matches training. This isolates *content removal* from *position drift*.

#### Length-hint tokens (`hint_length`, `test_hint_value`)
Orthogonal to all the above. When `hint_length=True` (currently `full_C*` only), each training sample carries one extra input token at position T+1 (between `start_state` and the CoT block) encoding the natural answer length `L = (real states emitted) + 1` (the +1 accounts for the trailing EOS). Vocab grows by `T` (one length-hint token per `L ∈ {2..T+1}`) and `context_len += 1`. At test, the eval functions (`evaluate_model`, `evaluate_model_forced`) take a `force_hint` argument: if int (default 2 = final-state-only), override the dataset's natural hint to probe internalization; if `None`, use the natural per-stage hint already in the inputs (used by the per-stage eval to measure on-distribution accuracy). With `hint_length=True` the eval path is uniform across curricula — plain prompt `[inputs, start, hint]`, generate, expect the answer in `<= L-1` state tokens — bypassing the `left`-prefill and `right`-sentinel-splice machinery.

#### Stagewise reinitialization knobs (also new)
At each curriculum stage transition, we can optionally:
- **`reset_optimizer`** — drop AdamW momentum and re-create the optimizer.
- **`reinit_MLP`** — wrap the LM in `StagewiseLMWrapper` and insert a freshly initialized 2-layer `PositionMLP` that runs **only at the answer position** (`target_pos = T`). Re-initialized at every stage. Currently wired only for `curr='left'`. Asks: *can the new "compressed" computation be localized to a fresh MLP slot at the answer position?*
- **`reinit_attn`** — re-initialize every attention block (GPT-2 `c_attn`/`c_proj` with residual-scaling, or NeoX `qkv`/`dense`).

These are independent knobs; the question is which (combinations) enable internalization without losing the previously learned reasoning.

#### Stage transitions
Two scheduling modes:
- **Threshold-based** (`threshold=<float>`): advance stage as soon as training loss falls below threshold. Old default.
- **Budget-based** (`threshold=None`): pre-allocate iterations per stage via `geometric_soft(budget, total_iters, alpha=curr_alpha)` — geometric weighting biases iterations toward later (harder) stages when `alpha>0`, uniform when `alpha=0`.

#### What we measure
- Training loss across stages, with vertical lines at stage transitions.
- Autoregressive accuracy at temperature 0 (greedy) and 1 (sampled), every `STEP=500` iters, computed via the custom `generate()` that stops at EOS.
- **OOD generalization**: same metric on input distributions biased by `p ∈ {0.2, 0.4, 0.6, 0.8}` (Binomial(n-1, p) per symbol for `Cn`, TV-fraction for others).
- Generated CoT lengths per evaluation (to detect whether the model is silently still emitting CoT).
- Per-stage transition times (`times_of_stage.npy`) — diagnostic of curriculum difficulty.
- For the MLP track only: teacher-projection alignment between student hidden states and each teacher layer, to detect implicit intermediate computation.

#### Output layout
Results land under `./results_exp_to_imp_post_summer/<run_tag>/<key_value_path>/`, with `<run_tag>` set in `main()` (currently `new_format_q0_Cn_uniform_dist`). Default-valued knobs (`reset_optimizer=False`, `reinit_MLP=False`, `reinit_attn=False`, `padded_input=False`, `mix_eos_pad=False`, `hint_length=False`, `test_hint_value=2`) are omitted from the path to keep it readable.
