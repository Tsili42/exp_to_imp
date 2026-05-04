# MLP CoT Experiments — Code & Results

This package contains the code, SLURM scripts, and pre-computed results for four
related MLP / chain-of-thought (CoT) curriculum experiments. Each experiment
trains feed-forward MLPs to learn Boolean / parity / circuit targets, comparing
a **direct** baseline against various **CoT-style curricula** (hint-removal,
target-shift, or 2-stage ablation).

## Directory layout

```
MLP_COT/
├── README.md                  # this file
├── requirements.txt           # python deps
├── code/                      # all python source (self-contained)
│   ├── boolean_function_learning.py   # core: models, distributions, training, plots
│   ├── run_experiments.py             # orchestrator (run_single_experiment)
│   ├── run_right_curriculum.py        # → results-mlp-cot/
│   ├── run_deep_function.py           # → results-mlp-cot-deep-function/
│   ├── run_target_shift.py            # → results-mlp-target-shift/
│   ├── run_teacher_student.py         # → results-mlp-teacher-student/
│   └── mlp_cot_plot_ablation.py       # combined Direct/Curriculum/2-Stage plots
├── slurm/                     # batch scripts used to launch the runs above
└── results-*/                 # pre-computed outputs (see below)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

`torch` should be installed with CUDA if a GPU is available; the runs were done
on RTX 2080 Ti GPUs (8h SLURM jobs).

## Reproduction

All runners write into a top-level `results-<name>/<YYYY-MM-DD>/<run-hash>/`
directory tree, relative to the working directory. Run from within `code/` (or
copy the files into the project root):

### 1. `results-mlp-cot/` — Right-curriculum hinted CoT (d=25, target=12)

The "regular" sweep (Direct + Curriculum cases) and the "2-stage" ablation are
two separate sweeps that are combined offline by `mlp_cot_plot_ablation.py`.

```bash
# Regular sweep (per-cell):
DOMAIN=bipolar HINT_MODE=neutral EPOCHS_PER_STAGE=100 \
CASE_INDEX=0 RERUN_INDEX=0 \
    sbatch slurm/submit_right_curriculum_d25_t12_v2.slurm
# (CASE_INDEX in {0,1}, RERUN_INDEX in {0,1,2}; sweep DOMAIN x HINT_MODE x EPOCHS_PER_STAGE)

# 2-stage ablation sweep:
DOMAIN=bipolar HINT_MODE=neutral EPOCHS_PER_STAGE=100 \
RERUN_INDEX=0 \
    sbatch slurm/submit_right_curriculum_d25_t12_v2_2stage.slurm

# Combine offline into Direct/Curriculum/2-Stage panels:
python code/mlp_cot_plot_ablation.py AUTO \
    --orig-root results-mlp-cot/<DATE_OF_REGULAR_SWEEP> \
    --abl-root  results-mlp-cot/<DATE_OF_2STAGE_SWEEP>
```

**NOTE on included results:** only the `2026-05-02` (2-stage ablation) results
are included here, plus the already-rendered combined plots in
`results-mlp-cot/2026-05-02/_ablation_plots/`. The `2026-04-27` regular results
needed to *regenerate* those plots are not bundled — to re-run the offline
combination you must reproduce the regular sweep yourself.

### 2. `results-mlp-cot-deep-function/` — Random alternating-circuit target

Two curricula on a depth-`L = log_2(d)` random AND/OR circuit: target-shift
(stage k = leftmost subtree of layer k) vs. hinted (input augmented with
internal-node activations, removed top-down).

```bash
sbatch slurm/submit_deep_function_d16_depth5.slurm
# variants: d16_depth{2,3,4,5}, sipser_m{2,3}_L{4,6}
```

Direct invocation:
```bash
python code/run_deep_function.py 16 --mode both --seed 42 --depth 5 --epochs 300
```

### 3. `results-mlp-target-shift/` — Target-shift curriculum on parities

Stage k trains the network on target `x_1*..*x_k` while the input distribution
stays uniform; final target is `x_1*..*x_d` (or `x_1*..*x_{target_n}`).

```bash
sbatch slurm/submit_target_shift_d25.slurm
# variants: d12_depth5, d25, d25_depth1, d25_depth5, d25_target12_depth5
```

Direct:
```bash
python code/run_target_shift.py 25 --domain bipolar --epochs 150 --track-first-layer
```

### 4. `results-mlp-teacher-student/` — Random ReLU teacher

Teacher = small random ReLU MLP (depth `L`, width 8). Student MLP gets teacher's
hidden activations as hint variables; CoT curriculum removes top layers of
hints stage by stage. Output: `sign(T(x))` (classification) or `T(x)` (raw
regression).

```bash
sbatch slurm/submit_teacher_student_L4_sign.slurm
# variants: L{3,4,5} x {raw,sign}; runs 3 teacher seeds (42, 43, 44) sequentially
```

Direct:
```bash
python code/run_teacher_student.py --d 20 --teacher-depth 4 --teacher-width 8 \
    --teacher-seed 42 --output sign --student-depth 4 --student-width 64 --epochs 300
```

## Result-file format

Each `<run-dir>/` contains:
- `parameters.json` — full experiment config (target, distribution, network,
  training, cases) used to spawn this run.
- `results.pkl` — main pickle with full per-step training/test metrics, basis-
  function projections, and (optionally) first-layer-weight snapshots.
- `_checkpoints/result_case<C>_run<R>.pkl` — per-(case, rerun) raw result
  pickles. Required by `mlp_cot_plot_ablation.py`.
- `_checkpoints/case<C>_run<R>/training_checkpoint.pt` — only present for runs
  that were preempted; deleted on clean completion.
- `_checkpoints/progress_case<C>.json` — sweep progress book-keeping.
- `*.png`, `*.pdf` — comparison and projection plots rendered at the end of
  each run.

## SLURM environment notes

The provided SLURM scripts hardcode `PROJECT_DIR=/share/project/medvedev-projects/PDS`
— edit each script to point at wherever you unpack this archive. They also
`source venv/bin/activate`; either create a venv at that path or remove that
line. The `--signal=B:USR1@120 --requeue` machinery handles SLURM preemption:
the runners install a `SIGUSR1` handler that writes a checkpoint and exits 42,
and the SLURM script then re-queues the job.
