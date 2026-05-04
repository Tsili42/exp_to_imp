#!/usr/bin/env python3
"""Run a teacher-student curriculum experiment on a random ReLU teacher.

Setup
=====
- Target: a fixed random ReLU MLP ("teacher") of configurable depth
  and small width. Output is either sign(T(x)) (classification) or
  T(x) (regression).
- CoT-hinted curriculum only: the input to the student is augmented
  with the teacher's hidden activations (layer 1 first, then layer 2,
  ..., then layer `teacher_depth`). At curriculum stage k, the top k
  layers of activations are removed (set to 0).
- A Direct baseline trains with no hints.
- The "student" is a ReLU MLP that may be **shallower or narrower**
  than the teacher, so that a depth separation can plausibly bite.

Usage:
    python run_teacher_student.py --d 20 --teacher-depth 4 \
        --teacher-width 8 --output sign --epochs 300
"""

import argparse
from boolean_function_learning import RandomReLUTeacher
from run_experiments import run_single_experiment


def create_teacher_student_experiment(
    d: int = 20,
    teacher_depth: int = 4,
    teacher_width: int = 8,
    teacher_seed: int = 42,
    output: str = "sign",
    student_depth: int = None,
    student_width: int = 64,
    student_lr: float = 0.003,
    batch_size: int = 64,
    epochs_override: int = None,
    epochs_per_stage: bool = True,
    skip_k: int = 1,
    track_first_layer: bool = False,
):
    """Create a teacher-student experiment config.

    Args:
        d: input dimension.
        teacher_depth, teacher_width, teacher_seed: teacher MLP config.
        output: "sign" or "raw".
        student_depth, student_width, student_lr, batch_size: student
            training config. student_depth defaults to teacher_depth
            (tight fit) but can be overridden to study depth ablations.
        epochs_override: epochs per stage (default) or total (with
            epochs_per_stage=False).
        skip_k: skip-k curriculum parameter for the hinted stages.
    """
    if student_depth is None:
        student_depth = teacher_depth

    # Build the teacher first so we know its hint count.
    teacher = RandomReLUTeacher(
        d=d, depth=teacher_depth, width=teacher_width, seed=teacher_seed,
        domain="bipolar", output=output,
    )
    num_hints = teacher_depth * teacher_width
    n_vars = d + 1 + num_hints

    # Rebuild teacher with n_vars so its expected .n_vars matches.
    teacher = RandomReLUTeacher(
        d=d, depth=teacher_depth, width=teacher_width, seed=teacher_seed,
        domain="bipolar", output=output, n_vars=n_vars,
    )

    # Number of curriculum stages (includes a final "no hints" stage).
    num_stages = (teacher_depth + 1 + skip_k - 1) // skip_k

    # Default training hyperparameters.
    max_epochs = 200

    if epochs_override is not None:
        if epochs_per_stage:
            max_epochs = epochs_override * num_stages
        else:
            max_epochs = epochs_override

    test_every = 500
    compute_accuracy = False  # Track error/MSE (works for sign and raw)

    # --- Cases ---
    # 1. Direct baseline: hinted layout but at final stage (no hints).
    direct_dist = {
        "type": "teacher_hinted",
        "_teacher": teacher,
        "curriculum_stage": num_stages - 1,
        "skip_k": skip_k,
        "num_stages": num_stages,
        "name": f"TeacherClean_d{d}_L{teacher_depth}",
    }
    cases = [{
        "name": f"Direct Training (d={d}, teacher_L={teacher_depth})",
        "plot_name": "Direct",
        "sample_distribution": direct_dist,
    }]

    # 2. Hinted curriculum: activation hints, top k layers removed at stage k.
    h_plot_name = f"Hinted{'_skip'+str(skip_k) if skip_k != 1 else ''}"
    cases.append({
        "name": f"Hinted Curriculum ({num_stages} stages"
                + (f", skip_k={skip_k}" if skip_k != 1 else "") + ")",
        "plot_name": h_plot_name,
        "sample_distribution": {
            "type": "teacher_hinted_full",
            "_teacher": teacher,
            "skip_k": skip_k,
            "num_stages": num_stages,
        },
    })

    # Loss distribution: clean (no-hints) evaluation.
    loss_dist = {
        "type": "teacher_hinted",
        "_teacher": teacher,
        "curriculum_stage": num_stages - 1,
        "skip_k": skip_k,
        "num_stages": num_stages,
        "name": f"TeacherClean_d{d}_L{teacher_depth}",
    }

    # Variable labels: data, sep, then L*width hidden activations.
    variable_labels = [f"x{i+1}" for i in range(d)] + ["sep"]
    for l in range(1, teacher_depth + 1):
        for u in range(teacher_width):
            variable_labels.append(f"h{l}_{u}")
    assert len(variable_labels) == n_vars, (
        f"variable_labels length {len(variable_labels)} != n_vars {n_vars}")

    # Track basic projections on the input variables (meaningful Fourier
    # structure is not obvious for a random teacher, but tracking single
    # vars is always valid).
    basis_fns = ["1"] + [f"x{i+1}" for i in range(min(d, 8))]

    exp_name = (f"Teacher-Student d={d} L={teacher_depth} w_T={teacher_width} "
                f"out={output} seed={teacher_seed}: {teacher.expression}")

    return {
        "name": exp_name,
        "output_prefix": "results-mlp-teacher-student",
        "n_vars": n_vars,
        "domain": "bipolar",
        "num_reruns": 3,

        "target_function": {
            "type": "teacher_relu",
            "_teacher": teacher,
        },

        "network": {
            "depth": student_depth,
            "width": student_width,
            "learning_rate": student_lr,
            "batch_size": batch_size,
            "lr_scheduler_step_size": None,
            "lr_scheduler_gamma": None,
        },

        "training": {
            "max_epochs": max_epochs,
            "test_every": test_every,
            "test_sample_size": 5000,
            "computation_mode": "sample",
            "compute_accuracy": compute_accuracy,
        },

        "loss_distribution": loss_dist,
        "cases": cases,
        "basis_functions": basis_fns,
        "projection_distribution_mode": "loss",
        "track_first_layer": track_first_layer,
        "variable_labels": variable_labels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run teacher-student curriculum experiment.")
    parser.add_argument("--d", type=int, default=20,
                        help="Input dimension.")
    parser.add_argument("--teacher-depth", type=int, default=4,
                        help="Teacher MLP hidden layers.")
    parser.add_argument("--teacher-width", type=int, default=8,
                        help="Teacher MLP width.")
    parser.add_argument("--teacher-seed", type=int, default=42,
                        help="Teacher weight seed.")
    parser.add_argument("--output", type=str, default="sign",
                        choices=["sign", "raw"],
                        help="sign = classification, raw = regression.")
    parser.add_argument("--student-depth", type=int, default=None,
                        help="Student MLP depth (default = teacher depth).")
    parser.add_argument("--student-width", type=int, default=64,
                        help="Student MLP width (kept small on purpose).")
    parser.add_argument("--student-lr", type=float, default=0.003)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Epochs PER stage (default) or total "
                             "(with --epochs-total).")
    parser.add_argument("--epochs-total", action="store_true")
    parser.add_argument("--skip-k", type=int, default=1)
    parser.add_argument("--max-wall-seconds", type=int, default=None)
    parser.add_argument("--track-first-layer", action="store_true")
    args = parser.parse_args()

    print(f"Teacher-Student Experiment")
    print(f"  d={args.d}, teacher depth={args.teacher_depth}, "
          f"teacher width={args.teacher_width}, output={args.output}")
    print(f"  student depth={args.student_depth or args.teacher_depth}, "
          f"width={args.student_width}")
    print("=" * 60)

    experiment = create_teacher_student_experiment(
        d=args.d,
        teacher_depth=args.teacher_depth,
        teacher_width=args.teacher_width,
        teacher_seed=args.teacher_seed,
        output=args.output,
        student_depth=args.student_depth,
        student_width=args.student_width,
        student_lr=args.student_lr,
        batch_size=args.batch_size,
        epochs_override=args.epochs,
        epochs_per_stage=not args.epochs_total,
        skip_k=args.skip_k,
        track_first_layer=args.track_first_layer,
    )
    if args.max_wall_seconds:
        experiment["max_wall_seconds"] = args.max_wall_seconds

    net = experiment["network"]
    train = experiment["training"]
    print(f"n_vars: {experiment['n_vars']}")
    print(f"Student: depth={net['depth']}, width={net['width']}, "
          f"lr={net['learning_rate']}")
    print(f"Training: epochs={train['max_epochs']}, "
          f"batch_size={net['batch_size']}")
    print(f"Cases: {[c['name'] for c in experiment['cases']]}")
    print("=" * 60)

    output_dir = run_single_experiment(experiment)
    print(f"\nExperiment completed!")
    print(f"Results: {output_dir}")
