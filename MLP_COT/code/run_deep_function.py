#!/usr/bin/env python3
"""Run a "deep function" curriculum experiment on a Random Alternating Circuit.

Setup
=====
- Target function: a RandomAlternatingCircuit with L = log2(d) layers of
  alternating AND/OR gates.
- Two curriculum variants:
    (a) Target-shift: stage k trains on the leftmost subtree at layer k.
    (b) Hinted (CoT): input augmented with all internal-node hints;
        stage k removes hints from the top k layers.
- Both curricula have L stages.
- A Direct baseline trains on the full circuit with no curriculum.

Usage:
    python run_deep_function.py 16 --mode both --seed 42 --depth 5
"""

import argparse
import math
from boolean_function_learning import (
    RandomAlternatingCircuit,
    CircuitSubtreeFunction,
    AlternatingCircuitHintedDistribution,
)
from run_experiments import run_single_experiment


def create_deep_function_experiment(d: int, mode: str = "both",
                                    domain: str = "bipolar",
                                    seed: int = 42,
                                    fan_in: int = 2,
                                    leaf_polarity: bool = False,
                                    skip_k: int = 1,
                                    epochs_override: int = None,
                                    epochs_per_stage: bool = True,
                                    depth_override: int = None,
                                    width_override: int = None,
                                    lr_override: float = None,
                                    batch_size_override: int = None,
                                    track_first_layer: bool = False):
    """Create a deep-function experiment for a given d.

    Args:
        d: Number of circuit inputs (must be fan_in^L for some L).
        mode: "target_shift", "hinted", or "both".
        domain: "bipolar" or "binary".
        seed: Random seed for the circuit construction.
        fan_in: Gate fan-in (d = fan_in^L).
        leaf_polarity: if True, randomize leaf literal/negation polarity.
        skip_k: Skip-k curriculum: at stage i, remove skip_k*i layers of
            hints (hinted) or train on subtree of depth skip_k*(i+1)
            (target-shift). skip_k=1 is the standard one-layer-per-stage.
        epochs_per_stage: if True (default), --epochs is interpreted per
            curriculum stage; total = epochs * num_stages.
    """
    # Validate d = fan_in^L.
    L = 0
    tmp = d
    while tmp > 1:
        if tmp % fan_in != 0:
            raise ValueError(
                f"d must be fan_in^L; got d={d}, fan_in={fan_in}")
        tmp //= fan_in
        L += 1
    if L < 2:
        raise ValueError(f"Need L >= 2; got L={L} from d={d}, fan_in={fan_in}")

    use_hinted = mode in ("hinted", "both")
    use_target_shift = mode in ("target_shift", "both")

    # We first build a placeholder circuit with n_vars=d to compute the
    # true hint count, then rebuild with the correct n_vars.
    _tmp = RandomAlternatingCircuit(d, n_vars=d, domain=domain, seed=seed,
                                    fan_in=fan_in, leaf_polarity=leaf_polarity)
    hint_count = _tmp.get_hint_count()
    n_vars = (d + 1 + hint_count) if use_hinted else d
    circuit = RandomAlternatingCircuit(d, n_vars=n_vars, domain=domain, seed=seed,
                                       fan_in=fan_in, leaf_polarity=leaf_polarity)

    # Number of curriculum stages under skip_k.
    num_stages = (L + skip_k - 1) // skip_k

    # Hyperparameters based on d.
    # Width is kept small on purpose so that any depth-separation barrier
    # actually bites — overly wide nets can brute-force Boolean
    # interpolation at depth 2. Use --width to override.
    if d <= 8:
        depth, width, max_epochs = 3, 128, 200
        lr, batch_size = 0.01, 64
        num_reruns = 3
    elif d <= 16:
        depth, width, max_epochs = 5, 128, 300
        lr, batch_size = 0.005, 64
        num_reruns = 3
    elif d <= 32:
        depth, width, max_epochs = 5, 128, 600
        lr, batch_size = 0.003, 64
        num_reruns = 3
    elif d <= 81:
        depth, width, max_epochs = 6, 128, 600
        lr, batch_size = 0.003, 64
        num_reruns = 3
    elif d <= 256:
        depth, width, max_epochs = 6, 256, 600
        lr, batch_size = 0.002, 128
        num_reruns = 2
    else:
        depth, width, max_epochs = 7, 512, 1000
        lr, batch_size = 0.002, 128
        num_reruns = 2

    if epochs_override is not None:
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

    test_every = 200 if d <= 8 else (500 if d <= 32 else 2000)

    # --- Target function config ---
    target_function_config = {
        "type": "alternating_circuit",
        "_circuit": circuit,
    }

    # --- Cases ---
    cases = []

    # 1. Direct baseline (always included)
    if use_hinted:
        # Use the hinted layout with all hints removed (= clean distribution)
        direct_dist = {
            "type": "alternating_circuit_hinted",
            "_circuit": circuit,
            "curriculum_stage": num_stages - 1,  # all hints removed
            "skip_k": skip_k,
            "num_stages": num_stages,
            "name": f"AltCircuitClean_d{d}",
        }
    else:
        direct_dist = {"type": "uniform"}

    cases.append({
        "name": f"Direct Training (d={d}, L={L})",
        "plot_name": "Direct",
        "sample_distribution": direct_dist,
    })

    # 2. Target-shift curriculum
    if use_target_shift:
        # num_stages stages: at stage i, target = subtree at depth
        # min(skip_k*(i+1), L). With skip_k=1 this reduces to the
        # original "depth 1, 2, ..., L" behavior.
        stage_target_configs = []
        for i in range(num_stages):
            layer_i = min(skip_k * (i + 1), L)
            stage_target_configs.append({
                "type": "circuit_subtree",
                "_circuit": circuit,
                "layer": layer_i,
                "node_idx": 0,
            })

        ts_plot_name = f"TargetShift{'_skip'+str(skip_k) if skip_k != 1 else ''}"
        ts_case = {
            "name": f"Target-Shift Curriculum ({num_stages} stages"
                    + (f", skip_k={skip_k}" if skip_k != 1 else "") + ")",
            "plot_name": ts_plot_name,
            "target_function_curriculum": stage_target_configs,
        }
        if use_hinted:
            # Use the clean (no-hint) distribution for target-shift
            ts_case["sample_distribution"] = {
                "type": "alternating_circuit_hinted",
                "_circuit": circuit,
                "curriculum_stage": num_stages - 1,
                "skip_k": skip_k,
                "num_stages": num_stages,
                "name": f"AltCircuitClean_d{d}",
            }
        else:
            ts_case["sample_distribution"] = {"type": "uniform"}
        cases.append(ts_case)

    # 3. Hinted (CoT) curriculum
    if use_hinted:
        h_plot_name = f"Hinted{'_skip'+str(skip_k) if skip_k != 1 else ''}"
        cases.append({
            "name": f"Hinted Curriculum ({num_stages} stages"
                    + (f", skip_k={skip_k}" if skip_k != 1 else "") + ")",
            "plot_name": h_plot_name,
            "sample_distribution": {
                "type": "alternating_circuit_hinted_full",
                "_circuit": circuit,
                "skip_k": skip_k,
                "num_stages": num_stages,
            },
        })

    # --- Loss distribution (for clean evaluation) ---
    if use_hinted:
        loss_dist = {
            "type": "alternating_circuit_hinted",
            "_circuit": circuit,
            "curriculum_stage": num_stages - 1,
            "skip_k": skip_k,
            "num_stages": num_stages,
            "name": f"AltCircuitClean_d{d}",
        }
    else:
        loss_dist = {"type": "uniform"}

    # --- Variable labels for first-layer plots ---
    if use_hinted:
        labels = [f"x{i+1}" for i in range(d)] + ["sep"]
        for l in range(1, L):
            gate = circuit.gate_type[l]
            num_nodes = circuit.get_layer_size(l)
            for idx in range(num_nodes):
                labels.append(f"L{l}_{gate[0]}{idx}")
        variable_labels = labels
    else:
        variable_labels = [f"x{i+1}" for i in range(d)]

    # Guard: when hinted, the computed label list length must equal n_vars.
    if use_hinted:
        assert len(variable_labels) == n_vars, (
            f"variable_labels length {len(variable_labels)} != n_vars {n_vars}")

    # --- Basis functions ---
    # For circuits, Fourier projections on monomials aren't directly
    # interpretable as circuit structure, but tracking a few simple ones
    # (constant + individual variables) shows what the network picks up.
    basis_fns = ["1"] + [f"x{i+1}" for i in range(min(d, 8))]

    exp_name = (f"Deep Function d={d} L={L} seed={seed} ({domain}): "
                f"Learning {circuit.expression}")

    return {
        "name": exp_name,
        "output_prefix": "results-mlp-cot-deep-function",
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
            "test_sample_size": min(5000, 2 ** (min(d, 20) - 3)),
            "computation_mode": "sample",
            "compute_accuracy": False,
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
        description="Run deep-function (alternating circuit) curriculum experiment")
    parser.add_argument("d", type=int, nargs="?", default=16,
                        help="Number of circuit inputs (must be power of 2).")
    parser.add_argument("--mode", type=str, default="both",
                        choices=["target_shift", "hinted", "both"],
                        help="Curriculum mode: target_shift, hinted, or both.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for circuit construction.")
    parser.add_argument("--domain", type=str, default="bipolar",
                        choices=["bipolar", "binary"])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Epochs PER curriculum stage by default. "
                             "Pass --epochs-total for old total semantics.")
    parser.add_argument("--epochs-total", action="store_true",
                        help="Treat --epochs as total (not per-stage).")
    parser.add_argument("--depth", type=int, default=None,
                        help="Override network depth.")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-wall-seconds", type=int, default=None)
    parser.add_argument("--track-first-layer", action="store_true",
                        help="Snapshot first-layer weights at every test step.")
    parser.add_argument("--fan-in", type=int, default=2,
                        help="Gate fan-in m; d must equal m^L.")
    parser.add_argument("--leaf-polarity", action="store_true",
                        help="Randomize leaf literal/negation polarity "
                             "(Sipser-style).")
    parser.add_argument("--skip-k", type=int, default=1,
                        help="Skip-k curriculum: remove k layers of hints "
                             "per stage / jump subtree depth by k per stage.")
    args = parser.parse_args()

    d = args.d
    # L derived from fan_in
    L = 0
    tmp = d
    while tmp > 1:
        if tmp % args.fan_in != 0:
            raise ValueError(f"d={d} is not a power of fan_in={args.fan_in}")
        tmp //= args.fan_in
        L += 1

    gate_pattern = ", ".join("AND" if l % 2 == 1 else "OR" for l in range(1, L + 1))
    print(f"Running Deep Function Experiment: d={d}, L={L}, seed={args.seed}")
    print(f"  Mode: {args.mode}")
    print(f"  Domain: {args.domain}")
    print(f"  Gate pattern (layers 1..{L}): {gate_pattern}")
    print("=" * 60)

    experiment = create_deep_function_experiment(
        d, mode=args.mode,
        domain=args.domain,
        seed=args.seed,
        fan_in=args.fan_in,
        leaf_polarity=args.leaf_polarity,
        skip_k=args.skip_k,
        epochs_override=args.epochs,
        epochs_per_stage=not args.epochs_total,
        depth_override=args.depth,
        width_override=args.width,
        lr_override=args.lr,
        batch_size_override=args.batch_size,
        track_first_layer=args.track_first_layer,
    )
    if args.max_wall_seconds:
        experiment["max_wall_seconds"] = args.max_wall_seconds

    net = experiment["network"]
    train = experiment["training"]
    print(f"Network: depth={net['depth']}, width={net['width']}, lr={net['learning_rate']}")
    print(f"Training: epochs={train['max_epochs']}, batch_size={net['batch_size']}")
    print(f"n_vars: {experiment['n_vars']}")
    print(f"Cases: {len(experiment['cases'])}")
    for c in experiment["cases"]:
        print(f"  - {c['name']}")
    print("=" * 60)

    try:
        output_dir = run_single_experiment(experiment)
        print(f"\nExperiment completed!")
        print(f"Results: {output_dir}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
