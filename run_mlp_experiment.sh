#!/usr/bin/env bash

# ─── Default hyperparameters ────────────────────────────
D=8
WIDTH=None
DEPTH=None
BATCH_SIZE=64
LR=1e-3
TOTAL_STEPS=5000
SWITCH_THRESHOLD=0.01
DATASET_SIZE=10000
SAVE_DIR="./results_mlp"

# ─── Curriculum phases (empty for default single-phase) ──
# e.g.: PHASES='[{"input_layers":[0],"output_layers":[1],"threshold":0.01}]'
PHASES=""

# ─── Flags ─────────────────────────────────────────────
RECORD_FINAL=""                  # --record_final
RECORD_ALL_OUTPUTS=""            # --record_all_outputs
RECORD_OUTPUTS_EVERY=500         # --record_outputs_every_number_of_steps
RECORD_TEACHER_PROJECTIONS="--record_teacher_projections"
TEACHER_PROJ_EVERY=500
TEACHER_PROJ_NSAMPLES=2000

# ─── Build phases argument as an array ──────────────────
if [ -n "$PHASES" ]; then
  PHASES_ARG=(--phases "$PHASES")
else
  PHASES_ARG=()
fi

# ─── Run ────────────────────────────────────────────────
python mlp_layer_by_layer_cot.py \
  --d "$D" \
  --width "$WIDTH" \
  --depth "$DEPTH" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --total_steps "$TOTAL_STEPS" \
  --switch_threshold "$SWITCH_THRESHOLD" \
  --dataset_size "$DATASET_SIZE" \
  --save_dir "$SAVE_DIR" \
  $RECORD_FINAL \
  $RECORD_ALL_OUTPUTS \
  --record_outputs_every_number_of_steps "$RECORD_OUTPUTS_EVERY" \
  $RECORD_TEACHER_PROJECTIONS \
  --teacher_proj_every "$TEACHER_PROJ_EVERY" \
  --teacher_proj_n_samples "$TEACHER_PROJ_NSAMPLES" \
  "${PHASES_ARG[@]}"
