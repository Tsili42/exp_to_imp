# past_runs

Ledger of submitted sweeps. Newest at top. One entry per `sbatch`.

---

## 2026-05-04 — `c2_bu_hint` and `c2_eos_pad_hint` — length-hint sweeps on C₂

**Jobs**: `2011831` (`c2_bu_hint`, array `1-105%15`) and `2011832` (`c2_eos_pad_hint`, array `1-45%15`)
**Drivers**: `launch_c2_batch_uniform_hint.py`, `launch_c2_mixture_eos_pad_hint.py`
**Submit scripts**: `submit_c2_batch_uniform_hint.slurm`, `submit_c2_mixture_eos_pad_hint.slurm`
**Output root**: `./results_exp_to_imp_post_summer/new_format_q0_Cn_uniform_dist/`

**Question**: Do explicit answer-length hints make CoT internalization happen reliably under the two previous hint-free mixture modes (batch-uniform / EOS-padded)? Each training sample carries an extra input token at position T+1 encoding L = (real states) + 1 (the +1 is for the trailing EOS). At test we override to L=2 (final-state-only). The internalization probe is uniform across all curricula: prompt = [inputs, start, hint=2], generate, expect <=1 state token then EOS.

**Grids**:
- `c2_bu_hint` (105 = 3 × 7 × 5): hard removal (`padded_input=False, mix_eos_pad=False`) covers all 7 curricula (`none/left/right/linear_composition/mix_left/mix_right/mix_linear`); the 4 non-mix rows are the with-hint baselines reused by the EOS-pad sweep.
- `c2_eos_pad_hint` (45 = 3 × 3 × 5): EOS-padded mixture (`padded_input=False, mix_eos_pad=True`), 3 mix curricula only; non-mix baselines come from `c2_bu_hint`.
- Shared fixed: `T ∈ {10, 15, 20}`, `seed ∈ {42..46}`, `task=full_C2, depth=4, d_embd=256, n_heads=8, lr=3e-4, B=128, iters=50000, threshold=None, curr_alpha=0.0, reset_optimizer=True, model_type=gpt2, hint_length=True, test_hint_value=2`.

**Per-config artifacts**: same as previous (loss / acc / lengths / forced / OOD / per_stage / curriculum_stats / times_of_stage). Path includes `hint_length_True` segment; `test_hint_value=2` is the default and is omitted.

**Resource profile**: `--gpus=1 --cpus-per-task=2 --time=8:00:00`, throttled to 15 concurrent per array.

**Code changes that landed in this run**:
- `utils.py` — `FullContextDataset.hint_length` arg. Inserts a hint token at position T+1 reflecting L = `(states_block != -1).sum() + 1`. Vocab layout for `full_C*`: `[inputs(0..n-1), start(n), states(n+1..2n-1), EOS(2n), sentinel(2n+1, only if padded), hint_2..hint_{T+1} (T tokens, only if hint_length)]`. Y-mask extends by 1 (hint position is given, not predicted). `mix_eos_pad` target length grows from 2T+1 to 2T+2. Currently full_C* only; raises NotImplementedError elsewhere.
- `model_utils.py` — `get_model` reads `args.hint_length` (via `getattr` for back-compat); for `full_C*`, `vocab_size += T` and `context_len += 1` when enabled. `evaluate_model` and `evaluate_model_forced` gain `hint_length` and `force_hint` args. With `hint_length=True`, eval takes a uniform plain-prompt path: `prompt = [inputs[:, :T+1], hint_token(force_hint)]` (or `inputs[:, :T+2]` if `force_hint=None`, using the dataset's natural per-stage hint). This bypasses the `left`-prefill and `right`-sentinel-splice machinery — the test probe is identical across curricula.
- `exp_to_imp_transformer_full_context.py` — plumbed `hint_length` and `test_hint_value` (default 2) through `my_args`, `get_args`, dataset constructions, per-stage eval datasets, all `evaluate_model` and `evaluate_model_forced` calls, grid, and path-skipping (defaults `hint_length=False`, `test_hint_value=2` omitted from path). Per-stage eval uses `force_hint=None` (natural per-stage hint) so it measures on-distribution accuracy per stage, not the internalization probe.
- All five existing launchers (`launch_c2_mixture*.py`, `launch_c2_mixture_eos_pad.py`, `launch_c2_mixture_neox.py`) gained `'hint_length': [False], 'test_hint_value': [2]` in their grids so the now-required config keys don't KeyError.

---

## 2026-05-04 — `c2_eos_pad` — hint-free mixture (EOS-padded) on C₂

**Job**: `2011772` (SLURM array `1-45%15`)
**Driver**: `launch_c2_mixture_eos_pad.py`
**Submit script**: `submit_c2_mixture_eos_pad.slurm`
**Output root**: `./results_exp_to_imp_post_summer/new_format_q0_Cn_uniform_dist/`

**Question**: Does mixture training induce CoT internalization when the *length hint* is removed? The previously-run sentinel mixture (2026-05-02) gave the model a constant-length input with sentinels marking the dropped CoT positions and the answer slot pinned at position 2T — i.e., an explicit positional length hint. This sweep removes that hint: per-sample stage drawn uniformly from `{1..T}`; variable-length sequence right-padded with EOS to a fixed length 2T+1; y masked to `-1` past the true sequence end so padded positions contribute no loss. Model still supervised to emit EOS at the true end, but no sentinel pattern or fixed answer position reveals the stage.

**Grid** (3 × 3 × 5 = 45):
- `task = full_C2`
- `T ∈ {10, 15, 20}`
- `curr_type ∈ {mix_left, mix_right, mix_linear}`
- `seed ∈ {42, 43, 44, 45, 46}`
- Fixed: `depth=4, d_embd=256, n_heads=8, mpl_width=None, lr=3e-4, B=128, iters=50000, threshold=None, curr_alpha=0.0, reset_optimizer=True, model_type=gpt2, padded_input=False, mix_eos_pad=True, reinit_MLP=False, reinit_attn=False`.

**Comparisons (not duplicated here, already exist)**: the corresponding non-mixture unpadded curricula (`none/left/right/linear_composition` with `padded_input=False`) from `launch_c2_mixture_unpadded.py` (2026-05-02-ish) are the appropriate hint-free baselines for this sweep. The same launcher's `mix_*` rows (option ii flavor A: batch-uniform, one stage per batch) are the second hint-free mixture variant — also already done, no resubmission needed.

**Per-config artifacts**: same as 2026-05-02 — `train_loss.npy`, `acc.npy`, `lengths.npy`, `acc_forced.npy`, `ood_acc.npy`, `ood_acc_forced.npy`, `per_stage_acc.npy`, `curriculum_stats.npy`, `times_of_stage.npy`, plus `figures/{train_loss,acc}.pdf`. Path includes `mix_eos_pad_True` segment.

**Resource profile**: `--gpus=1 --cpus-per-task=2 --time=8:00:00`, throttled to 15 concurrent.

**Code changes that landed in this run**:
- `utils.py` — new `mix_eos_pad` arg on `FullContextDataset`. When True (mixture only, requires `padded_input=False`): per-yield random stage; after building x/y, right-pad x with `eos_token` and y with `-1` to length 2T+1. Constructor guards reject the invalid combos (`mix_eos_pad` without a mixture; `mix_eos_pad` with `padded_input=True`).
- `exp_to_imp_transformer_full_context.py` — plumbed `mix_eos_pad` through `my_args`, `get_args`, dataset constructions (main + OOD), grid, and path-skipping (default False omitted from path).
- Existing launchers (`launch_c2_mixture.py`, `launch_c2_mixture_unpadded.py`, `launch_c2_mixture_neox.py`) gained `'mix_eos_pad': [False]` in their grids so the now-required config key doesn't KeyError.

---

## 2026-05-02 — `c2_mix` — curriculum vs mixture-of-stages on C₂

**Job**: `1965096` (SLURM array `1-105%30`)
**Driver**: `launch_c2_mixture.py`
**Submit script**: `submit_c2_mixture.slurm`
**Output root**: `./results_exp_to_imp_post_summer/new_format_q0_Cn_uniform_dist/`

**Question**: For `full_C2`, does training on a uniform mixture over all stages of a curriculum (`mix_left`, `mix_right`, `mix_linear`) match or beat the corresponding sequential curriculum (`left`, `right`, `linear_composition`) at internalizing CoT? `none` is the final-only baseline.

**Grid** (3 × 7 × 5 = 105):
- `task = full_C2`
- `T ∈ {10, 15, 20}`
- `curr_type ∈ {none, left, right, linear_composition, mix_left, mix_right, mix_linear}`
- `seed ∈ {42, 43, 44, 45, 46}`
- Fixed: `depth=4, d_embd=256, n_heads=8, mpl_width=None, lr=3e-4, B=128, iters=50000, threshold=None, curr_alpha=0.0, reset_optimizer=True, model_type=gpt2, padded_input=True` (forced for all so curriculum and mixture share the constant-length mechanism — isolates the curriculum-vs-mixture axis from the hard-vs-padded removal axis), `reinit_MLP=False, reinit_attn=False`.

**Per-config artifacts**: `train_loss.npy`, `acc.npy`, `lengths.npy`, `ood_acc.npy`, `per_stage_acc.npy` (mixtures only), `curriculum_stats.npy`, `times_of_stage.npy`, plus `figures/{train_loss,acc}.pdf`. ~1–2 MB each.

**Resource profile**: `--gpus=1 --cpus-per-task=2 --time=8:00:00`, no `--mem` (TTIC `CR_CPU`). Per-stage eval loaders use `num_workers=0` to avoid oversubscribing CPUs.

**Code changes that landed in this run** (also see git/diff if/when committed):
- `utils.py` — `mix_left`/`mix_right`/`mix_linear` in `FullContextDataset` + helpers `is_mixture_curriculum`, `underlying_curriculum`, `mixture_stage_range`. Mixtures draw a stage uniformly from `{1..T}` per sample; require `padded_input=True`; currently `full_C*` only.
- `model_utils.py` — `evaluate_model` plain-prompt branch extended to `none`/`linear_composition`/`mix_*` under padded mode; `get_model` `context_len` fixed for `none + padded_input=True` (was `T+2`, would overflow at `2T+1`).
- `exp_to_imp_transformer_full_context.py` — auto-flips `padded_input=True` for mixtures, skips stage advancement, builds T per-stage eval loaders, saves `per_stage_acc.npy`.

---
