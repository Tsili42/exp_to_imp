#!/usr/bin/env bash

# ─── Default hyperparameters ────────────────────────────
D=32
WIDTH=None
DEPTH=None
BATCH_SIZE=256
LR=1e-2
TOTAL_STEPS=500000
SWITCH_THRESHOLD=1e-3
FINAL_SWITCH_THRESHOLD=1e-3
DATASET_SIZE=200000 # do fresh data instead 

# mark as case_3
SAVE_DIR="./results_mlp/case_32_3_threshold"

# ─── Curriculum phases ──────────────────────────────────
# at phase t: input_layers=[0], output_layers=[t], threshold uses SWITCH_THRESHOLD
PHASES='[
  {"input_layers":[0],"output_layers":[1],"threshold":'"${SWITCH_THRESHOLD}"'},
  {"input_layers":[0],"output_layers":[2],"threshold":'"${SWITCH_THRESHOLD}"'},
  {"input_layers":[0],"output_layers":[3],"threshold":'"${SWITCH_THRESHOLD}"'},
  {"input_layers":[0],"output_layers":[4],"threshold":'"${SWITCH_THRESHOLD}"'},
  {"input_layers":[0],"output_layers":[5],"threshold":'"${SWITCH_THRESHOLD}"'}
]'
# PHASES='[{"input_layers":[0],"output_layers":[1],"num_steps":1000},
# {"input_layers":[0],"output_layers":[2],"num_steps":1000},
#   {"input_layers":[0],"output_layers":[3],"num_steps":1000}
# ]'

# ─── Flags ─────────────────────────────────────────────
RECORD_FINAL=""                  # --record_final (not used by script)
RECORD_ALL_OUTPUTS=""            # --record_all_outputs (not used by script)
RECORD_TEACHER_PROJECTIONS="--record_teacher_projections"
TEACHER_PROJ_EVERY=500
TEACHER_PROJ_NSAMPLES=5000

# ─── Build phases argument as an array ──────────────────
if [ -n "$PHASES" ]; then
  PHASES_ARG=(--phases "$PHASES")
else
  PHASES_ARG=()
fi

# ─── Run ────────────────────────────────────────────────
python mlp_centered.py \
  --d "$D" \
  --width "$WIDTH" \
  --depth "$DEPTH" \
  --batch_size "$BATCH_SIZE" \
  --lr "$LR" \
  --total_steps "$TOTAL_STEPS" \
  --dataset_size "$DATASET_SIZE" \
  --save_dir "$SAVE_DIR" \
  $RECORD_FINAL \
  $RECORD_ALL_OUTPUTS \
  $RECORD_TEACHER_PROJECTIONS \
  --teacher_proj_every "$TEACHER_PROJ_EVERY" \
  --teacher_proj_n_samples "$TEACHER_PROJ_NSAMPLES" \
  "${PHASES_ARG[@]}"
