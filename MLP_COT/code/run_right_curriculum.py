#!/usr/bin/env python3
"""
Simple script to run right curriculum experiments.
Usage:
    python run_right_curriculum.py [d_value] [--domain bipolar|binary] [--epochs N]
"""

import argparse
from run_experiments import run_single_experiment


def create_right_curriculum_experiment(d: int, domain: str = "bipolar",
                                       epochs_override: int = None, skip_k: int = None,
                                       depth_override: int = None, width_override: int = None,
                                       lr_override: float = None, batch_size_override: int = None,
                                       basis_functions_override: list = None,
                                       projection_distribution_mode: str = "loss",
                                       epochs_per_stage: bool = True,
                                       track_first_layer: bool = False,
                                       target_degree: int = None,
                                       num_stages_override: int = None,
                                       num_hints_override: int = None,
                                       include_separator: bool = True,
                                       removed_hint_mode: str = "neutral",
                                       direct_multiplier: float = 1.0,
                                       compute_accuracy: bool = False,
                                       skip_projection_plots: bool = False,
                                       two_stage_only: bool = False):
    """Create a right curriculum experiment for given d value and domain.

    Args:
        d: Number of data variables.
        domain: "bipolar" or "binary".
        epochs_override: Override max epochs.
        skip_k: If provided, add a 3rd case with skip-k curriculum.
        target_degree: Degree of the target parity (default: d).
            By default the curriculum has target_degree stages and target_degree-1
            hints (one hint per prefix of length 1..target_degree-1).
        num_stages_override: Override the number of curriculum stages.
        num_hints_override: Override the number of hint slots. When set, a
            compact layout is used: n_vars = d + (1 if include_separator else 0)
            + num_hints. When None, defaults to target_n - 1.
        include_separator: Whether to keep the separator slot at position d.
            For new compact-layout runs this is typically False.
        removed_hint_mode: "neutral" or "random".
        direct_multiplier: Multiplier for the direct-training case's max_epochs
            relative to the curriculum total. e.g. 2.0 ⇒ direct trains for 2×
            as many epochs as the full curriculum.
        compute_accuracy: If True, evaluate accuracy directly (in addition to loss).
        skip_projection_plots: If True, skip projection evolution plots.
    """
    target_n = target_degree if target_degree is not None else d
    if target_n > d:
        raise ValueError(f"target_degree ({target_n}) cannot exceed curriculum d ({d})")

    # Defaults: num_stages = target_n (sparsity), num_hints = target_n - 1.
    # Stage 0 has all num_hints hints active; stage num_hints has 0 hints.
    # Note: hint h_i = prefix product/XOR of x_1..x_i for i=1..num_hints. The
    # target h_{target_n} is NOT included as a hint.
    num_hints = num_hints_override if num_hints_override is not None else (target_n - 1)
    num_stages = num_stages_override if num_stages_override is not None else target_n
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if num_stages > num_hints + 1:
        raise ValueError(
            f"num_stages ({num_stages}) cannot exceed num_hints + 1 ({num_hints + 1})"
        )

    # Compact layout: n_vars = d + (sep?) + num_hints. No always-neutral slots.
    n_vars = d + (1 if include_separator else 0) + num_hints
    max_hint_degree = num_hints

    if domain == "bipolar":
        target_expression = "*".join([f"x{i+1}" for i in range(target_n)])
        target_function_config = {
            "type": "parity",
            "expression": target_expression
        }
    else:
        # Binary domain: mod-2 parity (XOR)
        target_expression = " XOR ".join([f"x{i+1}" for i in range(target_n)])
        target_function_config = {
            "type": "mod2_parity",
            "parity_indices": list(range(target_n))
        }

    # Scale parameters based on problem difficulty
    if d <= 3:
        depth, width, max_epochs = 2, 256, 100
        lr, batch_size = 0.02, 32
        num_reruns = 3
    elif d <= 5:
        depth, width, max_epochs = 3, 512, 200
        lr, batch_size = 0.01, 64
        num_reruns = 3
    elif d <= 10:
        depth, width, max_epochs = 4, 1024, 300
        lr, batch_size = 0.005, 64
        num_reruns = 3
    elif d <= 25:
        depth, width, max_epochs = 5, 1024, 600
        lr, batch_size = 0.003, 64
        num_reruns = 3
    else:
        depth, width, max_epochs = 5, 1024, 1500
        lr, batch_size = 0.002, 128
        num_reruns = 2

    if epochs_override is not None:
        # When epochs_per_stage=True, epochs_override specifies epochs per
        # curriculum stage, so total training epochs scale with num_stages.
        # The direct-training case runs for the same total for a fair compute
        # comparison. For the direct case this just trains the final stage
        # distribution for the whole duration.
        if epochs_per_stage:
            max_epochs = epochs_override * num_stages
        else:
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

    # Basis functions to track: keep it clean and focused
    # Track: constant, a few key prefix parities at curriculum milestones, and target
    if target_n <= 5:
        # Small target: track all prefix parities
        prefix_lengths = list(range(2, target_n + 1))
    elif target_n <= 10:
        # Medium target: constant, x1*x2, a few intermediates, target
        prefix_lengths = [2, target_n // 2, target_n]
    else:
        # Large target: constant, x1*x2, ~3 evenly spaced intermediates, target
        prefix_lengths = [2, target_n // 4, target_n // 2, 3 * target_n // 4, target_n]
    prefix_lengths = sorted(set(prefix_lengths))

    basis_fns = (
        ["1"] +
        ["*".join([f"x{i+1}" for i in range(length)]) for length in prefix_lengths]
    )
    if basis_functions_override:
        basis_fns = list(basis_functions_override)
    if skip_projection_plots:
        # Don't bother tracking projections we won't plot.
        basis_fns = []

    # Direct training: uses the final stage (no hints). Curriculum: full sweep
    # 0..num_stages-1.
    direct_stage = num_stages - 1

    common_dist_kwargs = {
        "num_hints": num_hints,
        "include_separator": include_separator,
        "removed_hint_mode": removed_hint_mode,
        "max_hint_degree": max_hint_degree,
    }

    direct_max_epochs = int(round(max_epochs * direct_multiplier)) if direct_multiplier != 1.0 else None

    direct_case = {
        "name": f"Direct Training (uniform on x1..x{d})",
        "plot_name": "Direct",
        "sample_distribution": {
            "type": "right_curriculum",
            "d": d,
            "curriculum_stage": direct_stage,
            **common_dist_kwargs,
        }
    }
    if direct_max_epochs is not None:
        direct_case["max_epochs"] = direct_max_epochs

    cases = [
        direct_case,
        {
            "name": f"Full Curriculum ({num_stages} stages)",
            "plot_name": "Curriculum",
            "sample_distribution": {
                "type": "right_curriculum_full",
                "d": d,
                "num_stages": num_stages,
                **common_dist_kwargs,
            }
        }
    ]

    if skip_k is not None and skip_k >= 2:
        skip_stages = list(range(0, d, skip_k))
        n_skip_stages = len(skip_stages)
        cases.append({
            "name": f"Skip-{skip_k} Curriculum ({n_skip_stages} stages)",
            "plot_name": f"Skip-{skip_k}",
            "sample_distribution": {
                "type": "right_curriculum_skip_k",
                "d": d,
                "skip_k": skip_k,
                **common_dist_kwargs,
            }
        })

    if two_stage_only:
        # Replace the cases list with a single 2-stage ablation case so this
        # is a separate experiment with its own dir/parameters.json. It's
        # *paired* with the regular run for plotting; the comparison script
        # combines results from both dirs offline.
        if direct_max_epochs is None:
            two_stage_total = 2 * max_epochs  # mirror direct_multiplier=2.0 default
        else:
            two_stage_total = direct_max_epochs
        cases = [{
            "name": f"2-Stage Ablation (all-hints -> no-hints, total={two_stage_total} epochs)",
            "plot_name": "2-Stage",
            "sample_distribution": {
                "type": "right_curriculum_two_stage",
                "d": d,
                "first_stage": 0,
                "last_stage": num_stages - 1,
                **common_dist_kwargs,
            },
            "max_epochs": two_stage_total,
        }]

    exp_name = (
        f"Right Curriculum d={d} ({domain}, hint={removed_hint_mode}, "
        f"stages={num_stages}): Learning {target_expression}"
    )
    if skip_k is not None:
        exp_name += f" [skip-{skip_k}]"
    if two_stage_only:
        exp_name += " [2stage-ablation]"

    # Variable labels for first-layer evolution plots
    def _hint_label(deg):
        if deg == 1:
            return "h(x1)"
        if deg == 2:
            return "h(x1*x2)"
        return f"h(x1*..*x{deg})"
    variable_labels = [f"x{i+1}" for i in range(d)]
    if include_separator:
        variable_labels.append("sep")
    variable_labels.extend(_hint_label(i) for i in range(1, num_hints + 1))

    return {
        "name": exp_name,
        "output_prefix": "results-mlp-cot",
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
            "lr_scheduler_gamma": None
        },

        "training": {
            "max_epochs": max_epochs,
            "test_every": test_every,
            "test_sample_size": min(5000, 2**(n_vars - 3)),
            "computation_mode": "sample",
            "compute_accuracy": compute_accuracy,
        },

        # Evaluate on clean distribution: all useful hints removed.
        # Note: clean = same layout but stage=num_stages-1 (no hints active).
        "loss_distribution": {
            "type": "right_curriculum",
            "d": d,
            "curriculum_stage": num_stages - 1,
            **common_dist_kwargs,
            "name": f"Clean_d{d}"
        },

        "cases": cases,

        "basis_functions": basis_fns,
        "projection_distribution_mode": projection_distribution_mode,
        # Track the target parity under the current-stage (hinted) distribution
        # only when projections are being plotted.
        "hinted_basis_functions": (
            None if skip_projection_plots
            else ([target_expression] if domain == "bipolar" else None)
        ),
        "track_first_layer": track_first_layer,
        "variable_labels": variable_labels,
        "skip_projection_plots": skip_projection_plots,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run right curriculum experiment")
    parser.add_argument("d", type=int, nargs="?", default=5, help="Parity degree d")
    parser.add_argument("--domain", type=str, default="bipolar", choices=["bipolar", "binary"],
                        help="Domain: bipolar {-1,+1} or binary {0,1}")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override training epochs. By default this is "
                             "interpreted as epochs PER curriculum stage "
                             "(total epochs = epochs * num_stages). Pass "
                             "--epochs-total to treat it as the total instead.")
    parser.add_argument("--epochs-total", action="store_true",
                        help="Treat --epochs as total (not per-stage).")
    parser.add_argument("--skip-k", type=int, default=None,
                        help="Add skip-k curriculum case (removes k hints at a time)")
    parser.add_argument("--depth", type=int, default=None, help="Override network depth")
    parser.add_argument("--width", type=int, default=None, help="Override network width")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--max-wall-seconds", type=int, default=None,
                        help="Max wall-clock seconds before checkpointing and exiting")
    parser.add_argument("--basis-functions", type=str, nargs="+", default=None,
                        help="Override basis functions to track for projections, e.g. "
                             "--basis-functions '1' 'x1*x2' 'x1*x2*x3*x4*x5'")
    parser.add_argument("--hinted-projections", action="store_true",
                        help="Sample projection points from the *current curriculum stage* "
                             "distribution instead of the loss (clean) distribution.")
    parser.add_argument("--track-first-layer", action="store_true",
                        help="Snapshot first-layer weights at every test step and produce "
                             "first-layer evolution plots.")
    parser.add_argument("--target-degree", type=int, default=None,
                        help="Override target function to be x1*..*x{target_degree} "
                             "(must be <= d). Defaults to d. Useful for studying a "
                             "smaller target on a larger curriculum.")
    parser.add_argument("--test-every", type=int, default=None,
                        help="Override test_every (default: 500 for d<=25)")
    parser.add_argument("--projection-sample-size", type=int, default=None,
                        help="Override projection sample size (default: 10000)")
    parser.add_argument("--case-index", type=int, default=None,
                        help="Run only this case index (0-based). For parallel execution.")
    parser.add_argument("--rerun-index", type=int, default=None,
                        help="Run only this rerun index (0-based). For parallel execution.")
    parser.add_argument("--num-stages", type=int, default=None,
                        help="Override number of curriculum stages. Default = target_degree "
                             "(sparsity), giving stages 0..target_degree-1. Stage 0 has all "
                             "hints active; stage num_stages-1 has the top (num_stages-1) hints removed.")
    parser.add_argument("--num-hints", type=int, default=None,
                        help="Override number of hint slots. Default = target_degree - 1 "
                             "(prefix products of length 1..target_degree-1). With this set, "
                             "compact layout is used: n_vars = d + (1 if include_separator else 0) + num_hints.")
    parser.add_argument("--include-separator", action="store_true",
                        help="Include neutral separator slot at position d. Default off in "
                             "this script (compact layout).")
    parser.add_argument("--removed-hint-mode", type=str, default="neutral",
                        choices=["neutral", "random"],
                        help="How to fill removed hint slots: 'neutral' (+1/0) or 'random' (uniform domain).")
    parser.add_argument("--direct-multiplier", type=float, default=1.0,
                        help="Multiplier for the direct-training case's max_epochs vs the "
                             "curriculum total. e.g. 2.0 ⇒ direct trains 2× as long.")
    parser.add_argument("--compute-accuracy", action="store_true",
                        help="Compute accuracy in addition to loss; emit accuracy plot panel.")
    parser.add_argument("--no-projections", action="store_true",
                        help="Skip projection-evolution plots (and clear basis_functions to "
                             "save compute).")
    parser.add_argument("--two-stage-only", action="store_true",
                        help="Run only a 2-stage ablation case (all-hints then no-hints), "
                             "with each phase taking T_c epochs (T_c = curriculum total). "
                             "Total epochs = 2*T_c so compute matches direct training. "
                             "Produces a separate experiment dir (different exp_name -> "
                             "different hash) for offline comparison plotting.")
    args = parser.parse_args()

    d = args.d
    domain = args.domain
    skip_k = args.skip_k

    print(f"Running Right Curriculum Experiment with d={d}, domain={domain}")
    print(f"Learning {'XOR' if domain == 'binary' else 'product'} parity")
    if skip_k is not None:
        skip_stages = list(range(0, d, skip_k))
        print(f"Skip-{skip_k} Curriculum: {len(skip_stages)} stages {skip_stages}")

    experiment = create_right_curriculum_experiment(
        d, domain=domain,
        epochs_override=args.epochs,
        skip_k=skip_k,
        depth_override=args.depth,
        width_override=args.width,
        lr_override=args.lr,
        batch_size_override=args.batch_size,
        basis_functions_override=args.basis_functions,
        projection_distribution_mode="hinted" if args.hinted_projections else "loss",
        epochs_per_stage=not args.epochs_total,
        track_first_layer=args.track_first_layer,
        target_degree=args.target_degree,
        num_stages_override=args.num_stages,
        num_hints_override=args.num_hints,
        include_separator=args.include_separator,
        removed_hint_mode=args.removed_hint_mode,
        direct_multiplier=args.direct_multiplier,
        compute_accuracy=args.compute_accuracy,
        skip_projection_plots=args.no_projections,
        two_stage_only=args.two_stage_only,
    )
    if args.max_wall_seconds:
        experiment["max_wall_seconds"] = args.max_wall_seconds
    if args.test_every is not None:
        experiment["training"]["test_every"] = args.test_every
    if args.projection_sample_size is not None:
        experiment["projection_sample_size"] = args.projection_sample_size
    if args.case_index is not None:
        experiment["only_case_index"] = args.case_index
    if args.rerun_index is not None:
        experiment["only_rerun_index"] = args.rerun_index
    net = experiment["network"]
    train = experiment["training"]
    print(f"Network: depth={net['depth']}, width={net['width']}, lr={net['learning_rate']}")
    print(f"Training: epochs={train['max_epochs']}, batch_size={net['batch_size']}")
    print(f"Mode: {train['computation_mode']}, test_samples={train['test_sample_size']}")
    print(f"Cases: {len(experiment['cases'])}")
    print("=" * 60)

    try:
        output_dir = run_single_experiment(experiment)
        print(f"\nExperiment completed!")
        print(f"Results: {output_dir}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
