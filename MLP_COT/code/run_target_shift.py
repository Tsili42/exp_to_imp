#!/usr/bin/env python3
"""Run a "target shift" curriculum experiment.

Setup
=====
- The model and input are over d dimensions (no auxiliary hint variables).
- We want to learn the final target f* = x1*..*xd.
- Training is done in d stages. At stage k (k=1..d) the network is trained
  against the *target* x1*..*xk while the input distribution stays uniform.
- The "Direct" baseline trains on f* the whole way through.

Hyperparameters mirror the previously-run d=25 right-curriculum experiment
except `depth` defaults to 2 instead of 5.

Usage:
    python run_target_shift.py 25 --basis-functions ... --track-first-layer
"""

import argparse
from run_experiments import run_single_experiment


def create_target_shift_experiment(d: int, domain: str = "bipolar",
                                   epochs_override: int = None,
                                   depth_override: int = None,
                                   width_override: int = None,
                                   lr_override: float = None,
                                   batch_size_override: int = None,
                                   basis_functions_override: list = None,
                                   track_first_layer: bool = False,
                                   target_degree: int = None):
    """Create a target-shift experiment for a given d.

    The model has n_vars = d (not 2d — there are no hint variables here).
    The training distribution is the uniform distribution.

    Args:
        d: Number of input variables.
        target_degree: Degree of the final target parity (default: d).
            Stages go from degree 2 to target_degree, giving
            target_degree - 1 stages total.
    """
    n_vars = d
    target_n = target_degree if target_degree is not None else d
    if target_n > d:
        raise ValueError(f"target_degree ({target_n}) cannot exceed d ({d})")

    # Stages: degree 2 through target_n (target_n - 1 stages).
    # Degree 1 (target = x_1) is trivial and skipped.
    num_stages = target_n - 1

    # Final target = x1*..*x_{target_n}
    final_expression = "*".join(f"x{i+1}" for i in range(target_n))
    target_function_config = {
        "type": "parity",
        "expression": final_expression,
    }

    # Per-stage targets: degree 2 to target_n
    stage_target_expressions = [
        "*".join(f"x{i+1}" for i in range(k))
        for k in range(2, target_n + 1)
    ]

    # Hyperparameters: same as the d25 right-curriculum run, but depth=2 by
    # default (the user explicitly asked for a 2-layer network here).
    depth = 2
    width = 1024
    lr = 0.003
    batch_size = 64
    max_epochs = 150
    num_reruns = 3
    if epochs_override is not None:
        max_epochs = epochs_override
    if depth_override is not None:
        depth = depth_override
    if width_override is not None:
        width = width_override
    if lr_override is not None:
        lr = lr_override
    if batch_size_override is not None:
        batch_size = batch_size_override

    test_every = 200 if d <= 10 else (500 if d <= 25 else 2000)

    # Default basis: constant, prefix parities at ~equal intervals, and target
    if basis_functions_override:
        basis_fns = list(basis_functions_override)
    else:
        if target_n <= 5:
            prefix_lengths = list(range(2, target_n + 1))
        elif target_n <= 10:
            prefix_lengths = [2, target_n // 2, target_n]
        else:
            prefix_lengths = [2, target_n // 4, target_n // 2, 3 * target_n // 4, target_n]
        prefix_lengths = sorted(set(prefix_lengths))
        basis_fns = (
            ["1"] +
            ["*".join(f"x{i+1}" for i in range(length)) for length in prefix_lengths]
        )

    cases = [
        {
            "name": f"Direct Training (uniform on x1..x{d})",
            "plot_name": "Direct",
            "sample_distribution": {"type": "uniform"},
        },
        {
            "name": f"Target-Shift Curriculum ({num_stages} stages)",
            "plot_name": "TargetShift",
            "sample_distribution": {"type": "uniform"},
            "target_function_curriculum": stage_target_expressions,
        },
    ]

    exp_name = f"Target-Shift d={d} ({domain}): Learning {final_expression}"

    return {
        "name": exp_name,
        "output_prefix": "results-mlp-target-shift",
        "n_vars": n_vars,
        "domain": domain,
        "num_reruns": num_reruns,

        "target_function": target_function_config,

        "network": {
            "depth": depth,
            "width": width,
            "learning_rate": lr,
            "batch_size": batch_size,
            "lr_scheduler_step_size": None,
            "lr_scheduler_gamma": None,
        },

        "training": {
            "max_epochs": max_epochs,
            "test_every": test_every,
            "test_sample_size": min(5000, 2 ** (n_vars - 3)),
            "computation_mode": "sample",
            "compute_accuracy": False,
        },

        # Loss distribution = uniform on the d-dim hypercube
        "loss_distribution": {"type": "uniform"},

        "cases": cases,

        "basis_functions": basis_fns,
        # Input distribution doesn't change between stages, so projections
        # are always against the loss distribution. Keep mode="loss".
        "projection_distribution_mode": "loss",
        "track_first_layer": track_first_layer,
        "variable_labels": [f"x{i+1}" for i in range(d)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run target-shift curriculum experiment")
    parser.add_argument("d", type=int, nargs="?", default=25,
                        help="Number of input variables.")
    parser.add_argument("--target-degree", type=int, default=None,
                        help="Degree of target parity (default: d). "
                             "Must be <= d.")
    parser.add_argument("--domain", type=str, default="bipolar",
                        choices=["bipolar", "binary"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None,
                        help="Override network depth (default 2).")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=int, default=None)
    parser.add_argument("--basis-functions", type=str, nargs="+", default=None,
                        help="Override basis functions to track.")
    parser.add_argument("--track-first-layer", action="store_true",
                        help="Snapshot first-layer weights at every test step.")
    args = parser.parse_args()

    d = args.d
    target_n = args.target_degree if args.target_degree is not None else d

    print(f"Running Target-Shift Experiment with d={d}, domain={args.domain}")
    print(f"  Final target: x1*..*x{target_n}")
    print(f"  Stage targets: x1*x2, x1*x2*x3, ..., x1*..*x{target_n}")
    print(f"  Stages: {target_n - 1}")
    print(f"  Input distribution: uniform on {{-1,+1}}^{d}")
    print("=" * 60)

    experiment = create_target_shift_experiment(
        d, domain=args.domain,
        epochs_override=args.epochs,
        depth_override=args.depth,
        width_override=args.width,
        lr_override=args.lr,
        batch_size_override=args.batch_size,
        basis_functions_override=args.basis_functions,
        track_first_layer=args.track_first_layer,
        target_degree=args.target_degree,
    )
    if args.max_wall_seconds:
        experiment["max_wall_seconds"] = args.max_wall_seconds

    net = experiment["network"]
    train = experiment["training"]
    print(f"Network: depth={net['depth']}, width={net['width']}, lr={net['learning_rate']}")
    print(f"Training: epochs={train['max_epochs']}, batch_size={net['batch_size']}")
    print(f"Mode: {train['computation_mode']}, test_samples={train['test_sample_size']}")
    print(f"Cases: {len(experiment['cases'])}")
    print(f"Basis: {experiment['basis_functions']}")
    print("=" * 60)

    try:
        output_dir = run_single_experiment(experiment)
        print(f"\nExperiment completed!")
        print(f"Results: {output_dir}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
