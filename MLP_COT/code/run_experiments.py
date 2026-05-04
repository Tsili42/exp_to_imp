#!/usr/bin/env python3
"""
Unified Experiment Runner for Boolean Function Learning

This script allows you to easily configure and run multiple experiments
with different target functions, distributions, and neural network parameters.
Supports both parity learning and decision tree learning experiments.

Usage:
    python run_experiments.py
    
Edit the EXPERIMENTS list below to configure your experiments.
"""

import signal
import subprocess
import sys
import time
import warnings
import os
import json
import pickle
import argparse
from typing import List, Dict, Any, Optional
from boolean_function_learning import (
    BooleanFunction,
    Mod2ParityFunction,
    NormalizedSparseFunction,
    DecisionTreeFunction,
    RandomAlternatingCircuit,
    CircuitSubtreeFunction,
    RandomReLUTeacher,
    AlternatingCircuitHintedDistribution,
    ParityDTHintedDistribution,
    TeacherActivationHintedDistribution,
    BooleanDistribution,
    BooleanFunctionLearner,
    plot_aggregated_training_comparison,
    plot_projection_evolution,
    plot_first_layer_evolution,
    plot_curriculum_comparison,
    plot_curriculum_projection_evolution,
    params_to_str
)


def _slurm_resubmit():
    """Resubmit the current SLURM job after checkpoint interruption.

    Uses the SLURM_SUBMIT_SCRIPT env var (set by our SLURM scripts) to
    resubmit via sbatch. Falls back to scontrol requeue.
    """
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if not slurm_job_id:
        print("Not running under SLURM. Re-run the same command to resume from checkpoint.")
        return

    submit_script = os.environ.get("SLURM_SUBMIT_SCRIPT")
    if submit_script and os.path.isfile(submit_script):
        print(f"Resubmitting via: sbatch {submit_script}")
        result = subprocess.run(["sbatch", submit_script], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"Resubmitted: {result.stdout.strip()}")
            return
        print(f"sbatch failed: {result.stderr.strip()}")

    # Fallback: try scontrol requeue
    print(f"Attempting scontrol requeue {slurm_job_id}...")
    result = subprocess.run(["scontrol", "requeue", slurm_job_id],
                            capture_output=True, text=True)
    if result.returncode == 0:
        print(f"Requeued job {slurm_job_id}")
    else:
        print(f"WARNING: requeue failed ({result.stderr.strip()}). Please resubmit manually.")


def _is_date_dir(name: str) -> bool:
    """Check if a directory name looks like a date (YYYY-MM-DD)."""
    import re
    return bool(re.match(r'^\d{4}-\d{2}-\d{2}$', name))


def _find_or_create_experiment_dir(prefix: str, exp_dir_name: str) -> str:
    """Find an existing experiment directory or create one under today's date.

    Matches by the unique hash suffix (last 6 hex chars) so that directory
    name truncation changes don't prevent finding existing checkpoints.

    Search order:
      1. <prefix>/<date>/<match>  (inside date subdirectories only)
      2. <prefix>/<match>          (legacy flat — auto-migrated to date it ran)
      3. ./<match>                 (legacy top-level — auto-migrated to <prefix>/<date>/)
    If not found, creates under <prefix>/<today>/<exp_dir_name>.

    Flat and top-level matches are automatically moved into
    <prefix>/<date>/ (using the dir's earliest file mtime) so all
    results end up date-organized.
    """
    from datetime import date
    import shutil
    # The hash suffix (last 6 hex chars) uniquely identifies the experiment
    hash_suffix = exp_dir_name.rsplit("_", 1)[-1]
    today = date.today().isoformat()

    def _match(candidate_name: str) -> bool:
        return candidate_name.endswith("_" + hash_suffix)

    def _dir_date(path: str) -> str:
        """Return the ISO date when a directory was created (earliest file mtime)."""
        from datetime import datetime
        earliest = os.path.getmtime(path)
        for f in os.listdir(path):
            fp = os.path.join(path, f)
            try:
                earliest = min(earliest, os.path.getmtime(fp))
            except OSError:
                pass
        return datetime.fromtimestamp(earliest).strftime('%Y-%m-%d')

    def _migrate(old_path: str) -> str:
        """Move a flat experiment dir into <prefix>/<date it ran>/."""
        run_date = _dir_date(old_path)
        new_parent = os.path.join(prefix, run_date)
        os.makedirs(new_parent, exist_ok=True)
        new_path = os.path.join(new_parent, os.path.basename(old_path))
        if old_path != new_path:
            print(f"Migrating experiment dir: {old_path} -> {new_path}")
            shutil.move(old_path, new_path)
        return new_path

    if os.path.isdir(prefix):
        # 1. Search inside date subdirectories (preferred)
        for entry in sorted(os.listdir(prefix)):
            entry_path = os.path.join(prefix, entry)
            if os.path.isdir(entry_path) and _is_date_dir(entry):
                for sub in os.listdir(entry_path):
                    if os.path.isdir(os.path.join(entry_path, sub)) and _match(sub):
                        return os.path.join(entry_path, sub)

        # 2. Legacy flat layout under prefix — migrate into date dir
        for entry in sorted(os.listdir(prefix)):
            entry_path = os.path.join(prefix, entry)
            if os.path.isdir(entry_path) and not _is_date_dir(entry) and _match(entry):
                return _migrate(entry_path)

    # 3. Legacy top-level (CWD) — migrate into prefix/date dir
    for entry in os.listdir("."):
        if os.path.isdir(entry) and _match(entry):
            return _migrate(entry)

    # 4. New experiment: create under today's date
    return os.path.join(prefix, today, exp_dir_name)


def serialize_learner_params(params: dict) -> dict:
    """Convert learner parameters to a JSON-serializable format with detailed info."""
    serialized = {}
    for k, v in params.items():
        if k == 'curriculum_target_functions' and v is not None:
            # Special handling for target curriculum (list of BooleanFunction-like)
            serialized[k] = []
            for tgt in v:
                serialized[k].append({
                    "type": tgt.__class__.__name__,
                    "expression": getattr(tgt, "expression", repr(tgt)),
                    "n_vars": getattr(tgt, "n_vars", None),
                    "domain": getattr(tgt, "domain", None),
                })
            continue
        if k == 'curriculum_distributions' and v is not None:
            # Special handling for curriculum distributions (list of distributions)
            serialized[k] = []
            for dist in v:
                dist_info = {
                    "type": dist.__class__.__name__,
                    "n_vars": dist.n_vars,
                    "domain": dist.domain,
                    "name": dist.name
                }
                # Add specific attributes
                if hasattr(dist, 'parity_var_indices'):
                    dist_info["parity_var_indices"] = dist.parity_var_indices
                if hasattr(dist, 'target_weight'):
                    dist_info["target_weight"] = dist.target_weight
                serialized[k].append(dist_info)
        elif hasattr(v, '__class__') and hasattr(v, '__dict__'):
            # For custom objects, create a structured representation
            if hasattr(v, 'expression'):  # BooleanFunction or DecisionTreeFunction
                serialized[k] = {
                    "type": v.__class__.__name__,
                    "expression": v.expression,
                    "n_vars": v.n_vars,
                    "domain": v.domain
                }
            elif hasattr(v, 'name'):  # BooleanDistribution
                obj_info = {
                    "type": v.__class__.__name__,
                    "n_vars": v.n_vars,
                    "domain": v.domain,
                    "name": v.name
                }
                # Add specific attributes for certain distribution types
                if hasattr(v, 'parity_var_indices'):
                    obj_info["parity_var_indices"] = v.parity_var_indices
                if hasattr(v, 'distributions'):
                    obj_info["component_distributions"] = [d.name for d in v.distributions]
                if hasattr(v, 'weights'):
                    obj_info["weights"] = v.weights.tolist() if hasattr(v.weights, 'tolist') else str(v.weights)
                if hasattr(v, 'target_weight'):
                    obj_info["target_weight"] = v.target_weight
                serialized[k] = obj_info
            else:
                serialized[k] = str(v)
        else:
            serialized[k] = v
    return serialized


def run_experiment_suite(num_reruns: int, learner_params: dict, train_params: dict,
                         checkpoint_dir: Optional[str] = None, case_index: int = 0,
                         wall_state: Optional[dict] = None,
                         only_rerun: Optional[int] = None):
    """Runs a learning experiment multiple times and returns all results.

    Args:
        num_reruns: Number of times to repeat the experiment
        learner_params: Parameters for BooleanFunctionLearner constructor
        train_params: Parameters for learner.train()
        checkpoint_dir: Directory for checkpoints and progress tracking (None = no checkpointing)
        case_index: Index of this case (for unique checkpoint file names)
        wall_state: Mutable dict {'deadline': float or None} shared with SIGUSR1 handler.
                    Using a dict so signal handler updates propagate here.
    """
    results_list = []
    # Use a simplified name for the progress bar description
    dist_name = learner_params['sample_distribution'].name
    suite_name = dist_name if len(dist_name) < 40 else dist_name[:37] + "..."
    print(f"--- Starting Suite: {suite_name} ({num_reruns} runs) ---")

    # Load progress if checkpointing is enabled
    progress_file = None
    completed_runs = []
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        progress_file = os.path.join(checkpoint_dir, f"progress_case{case_index}.json")
        if os.path.exists(progress_file):
            with open(progress_file, 'r') as f:
                progress = json.load(f)
            completed_runs = progress.get('completed_runs', [])
            # Load results from completed runs
            for run_idx in completed_runs:
                result_path = os.path.join(checkpoint_dir, f"result_case{case_index}_run{run_idx}.pkl")
                if os.path.exists(result_path):
                    with open(result_path, 'rb') as f:
                        results_list.append(pickle.load(f))
            print(f"  Resuming: {len(completed_runs)}/{num_reruns} runs already completed")

    for i in range(num_reruns):
        if only_rerun is not None and i != only_rerun:
            continue
        if i in completed_runs:
            print(f"  Run {i+1}/{num_reruns}... already completed, skipping")
            continue

        wall_deadline = wall_state.get('deadline') if wall_state else None
        if wall_deadline and time.time() >= wall_deadline:
            print(f"  Wall time limit reached — stopping before run {i+1}")
            return results_list

        print(f"  Run {i+1}/{num_reruns}...")

        # Check for an in-progress checkpoint for this run
        run_ckpt_dir = None
        resume_ckpt = None
        if checkpoint_dir:
            run_ckpt_dir = os.path.join(checkpoint_dir, f"case{case_index}_run{i}")
            os.makedirs(run_ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(run_ckpt_dir, 'training_checkpoint.pt')
            if os.path.exists(ckpt_path):
                resume_ckpt = ckpt_path
                print(f"    Found checkpoint, resuming...")

        # Create a new learner for each run to ensure fresh initialization
        learner = BooleanFunctionLearner(**learner_params)

        run_train_params = dict(train_params)
        if run_ckpt_dir:
            run_train_params['checkpoint_dir'] = run_ckpt_dir
        if resume_ckpt:
            run_train_params['resume_checkpoint'] = resume_ckpt
        # Re-read deadline from wall_state in case SIGUSR1 updated it
        wall_deadline = wall_state.get('deadline') if wall_state else None
        if wall_deadline:
            run_train_params['wall_deadline'] = wall_deadline

        results = learner.train(**run_train_params)

        # If training was interrupted, propagate up
        if results.get('interrupted'):
            print(f"  Run {i+1} interrupted — exiting suite")
            # Don't append to results_list; partial run saved in checkpoint
            return results_list

        results_list.append(results)

        # Save completed run result and update progress
        if checkpoint_dir:
            result_path = os.path.join(checkpoint_dir, f"result_case{case_index}_run{i}.pkl")
            with open(result_path, 'wb') as f:
                pickle.dump(results, f)
            completed_runs.append(i)
            with open(progress_file, 'w') as f:
                json.dump({'completed_runs': completed_runs}, f)
            # Clean up run checkpoint directory
            ckpt_path = os.path.join(run_ckpt_dir, 'training_checkpoint.pt')
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

    return results_list


def create_target_function(func_config: Dict[str, Any], n_vars: int, domain: str):
    """Create a target function based on configuration."""
    func_type = func_config["type"]
    
    if func_type == "parity":
        expression = func_config["expression"]
        return BooleanFunction(expression, n_vars=n_vars, domain=domain)
    
    elif func_type == "boolean_function":
        expression = func_config["expression"]
        return BooleanFunction(expression, n_vars=n_vars, domain=domain)
    
    elif func_type == "mod2_parity":
        parity_indices = func_config["parity_indices"]
        return Mod2ParityFunction(n_vars=n_vars, parity_indices=parity_indices)

    elif func_type == "normalized_sparse":
        monomials = func_config["monomials"]  # list of lists of 0-based indices
        return NormalizedSparseFunction(n_vars, monomials, domain)

    elif func_type == "decision_tree":
        tree_type = func_config.get("tree_type", "and4")
        return DecisionTreeFunction.create_specific_tree(n_vars, domain=domain, tree_type=tree_type)

    elif func_type == "alternating_circuit":
        # Expects a pre-built circuit object injected by the runner.
        circuit = func_config["_circuit"]
        return circuit

    elif func_type == "parity_dt":
        # Expects a pre-built ParityDecisionTree injected by the runner.
        return func_config["_tree"]

    elif func_type == "circuit_subtree":
        circuit = func_config["_circuit"]
        layer = func_config["layer"]
        node_idx = func_config.get("node_idx", 0)
        return CircuitSubtreeFunction(circuit, layer, node_idx)

    elif func_type == "teacher_relu":
        # Expects a pre-built RandomReLUTeacher object injected by the runner.
        return func_config["_teacher"]

    else:
        raise ValueError(f"Unknown function type: {func_type}")


def create_distribution(dist_config: Dict[str, Any], dist_factory, n_vars: int):
    """Create a distribution based on configuration."""
    dist_type = dist_config["type"]
    
    if dist_type == "uniform":
        return dist_factory.uniform()
    
    elif dist_type == "parity_support":
        parity_vars = dist_config["parity_var_indices"]
        name = dist_config.get("name", "ParitySupport")
        return dist_factory.parity_support(
            parity_var_indices=parity_vars,
            name=name
        )
    
    elif dist_type == "hamming_weight":
        target_weight = dist_config["target_weight"]
        name = dist_config.get("name", f"Hamming{target_weight}")
        return dist_factory.hamming_weight(
            target_weight=target_weight,
            name=name
        )
    
    elif dist_type == "mixture":
        component_configs = dist_config["components"]
        weights = dist_config["weights"]
        
        # Recursively create component distributions
        components = []
        for comp_config in component_configs:
            components.append(create_distribution(comp_config, dist_factory, n_vars))
        
        return dist_factory.mixture(components, weights)
    
    elif dist_type == "product_radamacher":
        prob_positive = dist_config["prob_positive"]
        name = dist_config.get("name", f"ProductRadamacher_p{prob_positive:.3f}")
        return dist_factory.product_radamacher(
            prob_positive=prob_positive,
            name=name
        )
    
    elif dist_type == "curriculum":
        # Special handling for curriculum - returns a list of distributions
        stages = dist_config["stages"]
        curriculum_dists = []
        for stage_config in stages:
            curriculum_dists.append(create_distribution(stage_config, dist_factory, n_vars))
        return curriculum_dists  # Return list instead of single distribution
    
    elif dist_type == "random_product":
        bias_range = dist_config.get("bias_range", 0.1)
        seed = dist_config.get("seed", None)
        name = dist_config.get("name", f"RandomProduct_bias{bias_range:.3f}")
        return dist_factory.random_product(
            bias_range=bias_range,
            seed=seed,
            name=name
        )
    
    elif dist_type == "random_projection":
        T = dist_config["T"]
        t = dist_config["t"]  
        b = dist_config["b"]
        seed = dist_config.get("seed", None)
        name = dist_config.get("name", f"RandomProjection_T{T}_t{t}_b{b}")
        return dist_factory.random_projection(
            T=T,
            t=t,
            b=b,
            seed=seed,
            name=name
        )
    
    elif dist_type == "right_curriculum":
        d = dist_config["d"]
        curriculum_stage = dist_config.get("curriculum_stage", 0)
        max_hint_degree = dist_config.get("max_hint_degree", None)
        num_hints = dist_config.get("num_hints", None)
        include_separator = dist_config.get("include_separator", True)
        removed_hint_mode = dist_config.get("removed_hint_mode", "neutral")
        name = dist_config.get("name", f"RightCurriculum_d{d}_stage{curriculum_stage}")
        return dist_factory.right_curriculum(
            d=d,
            curriculum_stage=curriculum_stage,
            name=name,
            max_hint_degree=max_hint_degree,
            num_hints=num_hints,
            include_separator=include_separator,
            removed_hint_mode=removed_hint_mode,
        )

    elif dist_type == "right_curriculum_full":
        # Automatically generate all curriculum stages for right curriculum
        d = dist_config["d"]
        num_stages = dist_config.get("num_stages", d)
        max_hint_degree = dist_config.get("max_hint_degree", None)
        num_hints = dist_config.get("num_hints", None)
        include_separator = dist_config.get("include_separator", True)
        removed_hint_mode = dist_config.get("removed_hint_mode", "neutral")
        name_prefix = dist_config.get("name", "RightCurriculum")

        # Create stages from 0 to num_stages-1
        curriculum_stages = []
        for stage in range(num_stages):
            stage_dist = {
                "type": "right_curriculum",
                "d": d,
                "curriculum_stage": stage,
                "max_hint_degree": max_hint_degree,
                "num_hints": num_hints,
                "include_separator": include_separator,
                "removed_hint_mode": removed_hint_mode,
                "name": f"{name_prefix}_Stage{stage}"
            }
            curriculum_stages.append(create_distribution(stage_dist, dist_factory, n_vars))

        return curriculum_stages  # Return list of distributions for curriculum

    elif dist_type == "right_curriculum_two_stage":
        # 2-stage ablation: train on first_stage (default 0, all hints) then
        # last_stage (default num_stages-1, no hints). The learner's curriculum
        # mechanism splits training time equally across stages, so this gives
        # T_c epochs to "all hints" then T_c epochs to "no hints" when
        # max_epochs = 2 * T_c.
        d = dist_config["d"]
        first_stage = dist_config.get("first_stage", 0)
        last_stage = dist_config["last_stage"]
        max_hint_degree = dist_config.get("max_hint_degree", None)
        num_hints = dist_config.get("num_hints", None)
        include_separator = dist_config.get("include_separator", True)
        removed_hint_mode = dist_config.get("removed_hint_mode", "neutral")
        name_prefix = dist_config.get("name", "RightCurriculumTwoStage")

        stages = []
        for stage_idx, label in [(first_stage, "first"), (last_stage, "last")]:
            stage_cfg = {
                "type": "right_curriculum",
                "d": d,
                "curriculum_stage": stage_idx,
                "max_hint_degree": max_hint_degree,
                "num_hints": num_hints,
                "include_separator": include_separator,
                "removed_hint_mode": removed_hint_mode,
                "name": f"{name_prefix}_Stage{stage_idx}_{label}",
            }
            stages.append(create_distribution(stage_cfg, dist_factory, n_vars))
        return stages

    elif dist_type == "right_curriculum_mixture":
        # Uniform mixture of all hinted curriculum stages (0 through d-2)
        d = dist_config["d"]
        name_prefix = dist_config.get("name", "RightCurriculumMixture")
        num_hinted = d - 1  # stages 0..d-2

        components = []
        for stage in range(num_hinted):
            stage_dist = {
                "type": "right_curriculum",
                "d": d,
                "curriculum_stage": stage,
                "name": f"{name_prefix}_Stage{stage}"
            }
            components.append(create_distribution(stage_dist, dist_factory, n_vars))

        weights = [1.0 / num_hinted] * num_hinted
        return dist_factory.mixture(components, weights)

    elif dist_type == "right_curriculum_mixture_custom":
        # Custom weighted mixture of selected curriculum stages + uniform (stage d-1)
        d = dist_config["d"]
        stages = dist_config["stages"]  # list of stage indices to include
        uniform_weight = dist_config.get("uniform_weight", 0.5)
        name_prefix = dist_config.get("name", "RightCurriculumMixtureCustom")

        num_stages = len(stages)
        remaining_weight = 1.0 - uniform_weight
        stage_weight = remaining_weight / num_stages

        components = []
        weights = []
        for stage in stages:
            stage_dist = {
                "type": "right_curriculum",
                "d": d,
                "curriculum_stage": stage,
                "name": f"{name_prefix}_Stage{stage}"
            }
            components.append(create_distribution(stage_dist, dist_factory, n_vars))
            weights.append(stage_weight)

        # Add uniform component (stage d-1 = no hints)
        uniform_dist = {
            "type": "right_curriculum",
            "d": d,
            "curriculum_stage": d - 1,
            "name": f"{name_prefix}_Uniform"
        }
        components.append(create_distribution(uniform_dist, dist_factory, n_vars))
        weights.append(uniform_weight)

        return dist_factory.mixture(components, weights)

    elif dist_type == "point_set":
        points = dist_config["points"]
        name = dist_config.get("name", "PointSet")
        return dist_factory.point_set(points, name=name)

    elif dist_type == "weighted_point_set":
        points = dist_config["points"]
        weights = dist_config["weights"]
        name = dist_config.get("name", "WeightedPointSet")
        return dist_factory.weighted_point_set(points, weights, name=name)

    elif dist_type == "sparse_na_mq":
        r = dist_config["r"]
        seed = dist_config.get("seed", 42)
        name = dist_config.get("name", None)
        return dist_factory.sparse_na_mq(r, seed=seed, name=name)

    elif dist_type == "right_curriculum_skip_k":
        # Skip-k curriculum: remove k hints at a time from the right
        d = dist_config["d"]
        skip_k = dist_config["skip_k"]
        name_prefix = dist_config.get("name", f"RightCurriculumSkip{skip_k}")

        stages = list(range(0, d, skip_k))
        curriculum_stages = []
        for stage in stages:
            stage_dist = {
                "type": "right_curriculum",
                "d": d,
                "curriculum_stage": stage,
                "name": f"{name_prefix}_Stage{stage}"
            }
            curriculum_stages.append(create_distribution(stage_dist, dist_factory, n_vars))

        return curriculum_stages  # Return list of distributions for curriculum

    elif dist_type == "parity_dt_hinted":
        tree = dist_config["_tree"]
        d = dist_config["d"]
        stage = dist_config["curriculum_stage"]
        granularity = dist_config.get("granularity", "per_layer_half")
        removed_hint_mode = dist_config.get("removed_hint_mode", "neutral")
        return ParityDTHintedDistribution(
            tree=tree, d=d, curriculum_stage=stage,
            granularity=granularity, removed_hint_mode=removed_hint_mode,
            domain="bipolar",
            name=dist_config.get("name", f"ParityDTHinted_Stage{stage}"))

    elif dist_type == "parity_dt_hinted_full":
        tree = dist_config["_tree"]
        d = dist_config["d"]
        granularity = dist_config.get("granularity", "per_layer_half")
        removed_hint_mode = dist_config.get("removed_hint_mode", "neutral")
        # Determine num_stages from a probe instance (cheap).
        probe = ParityDTHintedDistribution(
            tree=tree, d=d, curriculum_stage=0,
            granularity=granularity, removed_hint_mode=removed_hint_mode)
        num_stages = probe.num_stages
        stages = []
        for stage in range(num_stages):
            stages.append(ParityDTHintedDistribution(
                tree=tree, d=d, curriculum_stage=stage,
                granularity=granularity, removed_hint_mode=removed_hint_mode,
                domain="bipolar",
                name=f"ParityDTHinted_Stage{stage}_{granularity}_{removed_hint_mode}"))
        return stages  # curriculum list

    elif dist_type == "alternating_circuit_hinted":
        circuit = dist_config["_circuit"]
        stage = dist_config["curriculum_stage"]
        skip_k = dist_config.get("skip_k", 1)
        num_stages = dist_config.get("num_stages", None)
        return AlternatingCircuitHintedDistribution(
            circuit, curriculum_stage=stage, domain=circuit.domain,
            skip_k=skip_k, num_stages=num_stages,
            name=dist_config.get("name", f"AltCircuitHinted_Stage{stage}"))

    elif dist_type == "alternating_circuit_hinted_full":
        circuit = dist_config["_circuit"]
        skip_k = dist_config.get("skip_k", 1)
        num_stages = dist_config.get("num_stages",
                                     (circuit.L + skip_k - 1) // skip_k)
        stages = []
        for stage in range(num_stages):
            stages.append(AlternatingCircuitHintedDistribution(
                circuit, curriculum_stage=stage, domain=circuit.domain,
                skip_k=skip_k, num_stages=num_stages,
                name=f"AltCircuitHinted_Stage{stage}_skip{skip_k}"))
        return stages  # curriculum list

    elif dist_type == "teacher_hinted":
        teacher = dist_config["_teacher"]
        stage = dist_config["curriculum_stage"]
        skip_k = dist_config.get("skip_k", 1)
        num_stages = dist_config.get("num_stages", None)
        return TeacherActivationHintedDistribution(
            teacher, curriculum_stage=stage, domain=teacher.domain,
            skip_k=skip_k, num_stages=num_stages,
            name=dist_config.get("name", f"TeacherHinted_Stage{stage}"))

    elif dist_type == "teacher_hinted_full":
        teacher = dist_config["_teacher"]
        skip_k = dist_config.get("skip_k", 1)
        L_hint = teacher.depth  # number of hidden layers
        num_stages = dist_config.get("num_stages",
                                     (L_hint + skip_k) // skip_k)
        stages = []
        for stage in range(num_stages):
            stages.append(TeacherActivationHintedDistribution(
                teacher, curriculum_stage=stage, domain=teacher.domain,
                skip_k=skip_k, num_stages=num_stages,
                name=f"TeacherHinted_Stage{stage}_skip{skip_k}"))
        return stages

    else:
        raise ValueError(f"Unknown distribution type: {dist_type}")


def run_single_experiment(exp_config: Dict[str, Any]):
    """Run a single experiment based on configuration."""
    print(f"\n{'='*60}")
    print(f"RUNNING EXPERIMENT: {exp_config['name']}")
    print(f"{'='*60}")
    
    # Extract basic parameters
    n_vars = exp_config["n_vars"]
    domain = exp_config["domain"]
    num_reruns = exp_config["num_reruns"]
    
    # Network parameters
    network_depth = exp_config["network"]["depth"]
    network_width = exp_config["network"]["width"]
    learning_rate = exp_config["network"]["learning_rate"]
    batch_size = exp_config["network"]["batch_size"]
    
    # Optional scheduler parameters
    lr_scheduler_step_size = exp_config["network"].get("lr_scheduler_step_size", None)
    lr_scheduler_gamma = exp_config["network"].get("lr_scheduler_gamma", None)
    
    # Training parameters
    max_epochs = exp_config["training"]["max_epochs"]
    test_every = exp_config["training"]["test_every"]
    test_sample_size = exp_config["training"]["test_sample_size"]
    computation_mode = exp_config["training"]["computation_mode"]
    
    # Model evaluation parameters
    compute_accuracy = exp_config["training"].get("compute_accuracy", False)  # Default to False (compute error/loss directly)
    
    # Basis functions for projection evolution plots
    basis_functions = exp_config.get("basis_functions", ["1", "x1", "x2", "x1*x2"])
    # Optional additional basis functions whose projections are always computed
    # under the current curriculum stage distribution (hinted), regardless of
    # projection_distribution_mode.
    hinted_basis_functions = exp_config.get("hinted_basis_functions", None)

    # Maximum number of Fourier basis functions to compute for large n_vars (to avoid memory issues)
    max_fourier_basis = exp_config.get("max_fourier_basis", 1024)
    
    print(f"Target function: {exp_config['target_function']}")
    print(f"Domain: {domain}^{n_vars}")
    print(f"Network: depth={network_depth}, width={network_width}, lr={learning_rate}")
    print(f"Training: epochs={max_epochs}, batch_size={batch_size}")
    print(f"Number of reruns: {num_reruns}")
    metric_type = "accuracy" if compute_accuracy else "error (1-accuracy)"
    print(f"Evaluation metric: {metric_type}")
    print()
    
    if computation_mode == 'exact' and n_vars > 16:
        print(f"Warning: 'exact' mode with n_vars={n_vars} is memory-intensive and may crash.")
    
    # Create distribution factory
    dist_factory = BooleanDistribution(n_vars=n_vars, domain=domain)
    
    # Create target function
    target_func = create_target_function(exp_config["target_function"], n_vars, domain)
    
    # Create loss distribution (configurable, default: uniform)
    if "loss_distribution" in exp_config:
        loss_dist = create_distribution(exp_config["loss_distribution"], dist_factory, n_vars)
    else:
        loss_dist = dist_factory.uniform()
    
    # Optional new flags (default to legacy behavior).
    projection_distribution_mode = exp_config.get("projection_distribution_mode", "loss")
    track_first_layer = exp_config.get("track_first_layer", False)
    projection_sample_size = exp_config.get("projection_sample_size", 10000)

    # Base learner parameters
    skip_projection_plots = exp_config.get("skip_projection_plots", False)
    compute_projections = not skip_projection_plots and bool(basis_functions)
    base_learner_params = {
        "target_function": target_func,
        "loss_distribution": loss_dist,
        "network_depth": network_depth,
        "network_width": network_width,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "lr_scheduler_step_size": lr_scheduler_step_size,
        "lr_scheduler_gamma": lr_scheduler_gamma,
        "compute_accuracy": compute_accuracy,
        "max_fourier_basis": max_fourier_basis,
        "projection_basis_functions": basis_functions,
        "projection_distribution_mode": projection_distribution_mode,
        "hinted_projection_basis_functions": hinted_basis_functions,
        "track_first_layer": track_first_layer,
        "projection_sample_size": projection_sample_size,
        "compute_projections": compute_projections,
    }
    
    train_params = {
        "max_epochs": max_epochs,
        "test_every": test_every,
        "test_sample_size": test_sample_size,
        "computation_mode": computation_mode
    }
    
    # Create experiment cases (different sampling distributions)
    cases = exp_config["cases"]
    learner_params_list = []
    case_names = []
    plot_names = []
    
    for i, case_config in enumerate(cases):
        case_name = case_config["name"]
        case_names.append(case_name)
        
        # Use a separate, shorter name for plotting if provided
        plot_name = case_config.get("plot_name", case_name)
        plot_names.append(plot_name)
        if len(plot_name) > 30 and "plot_name" not in case_config:
            warnings.warn(f"Case name '{case_name}' is long. Consider adding a shorter 'plot_name' for cleaner filenames.")

        print(f"Case {i+1}: {case_name}")
        print(f"  Sample distribution: {case_config['sample_distribution']}")
        
        # Create sample distribution for this case
        sample_dist_or_curriculum = create_distribution(case_config["sample_distribution"], dist_factory, n_vars)
        
        # Create learner parameters for this case
        learner_params = base_learner_params.copy()
        
        # Check if this is a curriculum (list of distributions) or regular distribution
        if isinstance(sample_dist_or_curriculum, list):
            # This is a curriculum learning case
            learner_params['curriculum_distributions'] = sample_dist_or_curriculum
            learner_params['sample_distribution'] = sample_dist_or_curriculum[0]  # Use first as default
            print(f"  Curriculum with {len(sample_dist_or_curriculum)} stages")
        else:
            # Regular single distribution
            learner_params['sample_distribution'] = sample_dist_or_curriculum

        # Optional: target-shift curriculum. Each entry is a target_function
        # config (same shape as exp_config['target_function']) OR an
        # expression string (treated as a parity in the same domain).
        if "target_function_curriculum" in case_config:
            tf_curriculum = []
            for stage_cfg in case_config["target_function_curriculum"]:
                if isinstance(stage_cfg, str):
                    stage_cfg = {"type": "parity", "expression": stage_cfg}
                tf_curriculum.append(create_target_function(stage_cfg, n_vars, domain))
            learner_params['curriculum_target_functions'] = tf_curriculum
            print(f"  Target-shift curriculum with {len(tf_curriculum)} target stages")

        learner_params_list.append(learner_params)
    
    print()
    
    # Create clean function name for output directory
    func_config = exp_config["target_function"]
    if func_config["type"] == "parity":
        func_name = func_config["expression"]
    elif func_config["type"] == "mod2_parity":
        func_name = f"XOR_d{len(func_config['parity_indices'])}"
    elif func_config["type"] == "decision_tree":
        tree_type = func_config.get("tree_type", "and4")
        func_name = f"DecisionTree_{tree_type}"
    elif func_config["type"] == "alternating_circuit":
        circuit = func_config["_circuit"]
        func_name = (f"AltCircuit_d{circuit.d}_L{circuit.L}"
                     f"_m{circuit.fan_in}_s{circuit.seed}")
    elif func_config["type"] == "parity_dt":
        tree = func_config["_tree"]
        seed = func_config.get("_seed", 0)
        # Use data dim if provided (augmented n_vars otherwise).
        data_d = func_config.get("_d", tree.n_vars)
        func_name = f"ParityDT_d{data_d}_L{tree.L}_k{tree.k}_s{seed}"
    elif func_config["type"] == "teacher_relu":
        teacher = func_config["_teacher"]
        func_name = (f"TeacherReLU_d{teacher.d}_depth{teacher.depth}"
                     f"_w{teacher.width}_s{teacher.seed}_{teacher.output}")
    else:
        func_name = "UnknownFunction"
    
    # Create output directory
    exp_params = {
        "n_vars": n_vars,
        "f": func_name,
        "depth": network_depth,
        "width": network_width,
        "lr": learning_rate,
        "bs": batch_size,
        "epochs": max_epochs,
        "reruns": num_reruns
    }

    exp_dir_name = params_to_str({**exp_params, "exp": exp_config["name"].replace(" ", "_").replace("*", "").replace("/", "_")})
    prefix = exp_config.get("output_prefix", "results")
    output_dir = _find_or_create_experiment_dir(prefix, exp_dir_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save parameters to a file
    params_path = os.path.join(output_dir, "parameters.json")
    with open(params_path, 'w') as f:
        # Create a serializable version of the params
        full_params_log = {
            "experiment_config": exp_config,
            "experiment_params": exp_params,
            "train_params": train_params
        }
        # Add serialized learner params for each case
        for i, learner_params in enumerate(learner_params_list):
            full_params_log[f"learner_params_case_{i+1}"] = serialize_learner_params(learner_params)
        
        class _SafeEncoder(json.JSONEncoder):
            """Serialize non-JSON objects (e.g. _circuit) as their repr.

            Objects with `to_dict()` get a lossless structural representation
            (preferred for round-tripping, e.g. ParityDecisionTree). Other
            objects with `.expression` get a lossy {__type__, expression} dict.
            """
            def default(self, o):
                if hasattr(o, 'to_dict') and callable(o.to_dict):
                    return o.to_dict()
                if hasattr(o, 'expression'):
                    return {"__type__": o.__class__.__name__,
                            "expression": o.expression}
                return repr(o)
        json.dump(full_params_log, f, indent=4, cls=_SafeEncoder)
    print(f"Experiment parameters saved to {params_path}")
    
    # Compute wall-clock deadline if configured.
    # Use a mutable dict so the SIGUSR1 handler can update the deadline and
    # all downstream code (run_experiment_suite, training loop) sees the change.
    max_wall_seconds = exp_config.get("max_wall_seconds")
    wall_state = {'deadline': None}
    if max_wall_seconds:
        wall_state['deadline'] = time.time() + max_wall_seconds
        print(f"Wall-clock deadline set: {max_wall_seconds}s from now")

    # Install SIGUSR1 handler so SLURM pre-emption triggers graceful exit.
    # The training loop installs its own handler during training and restores
    # this one afterward, so this catches signals that arrive between runs.
    def _experiment_sigusr1_handler(signum, frame):
        print(f"\nReceived SIGUSR1 — will checkpoint and exit at next opportunity.")
        wall_state['deadline'] = time.time()

    prev_handler = signal.signal(signal.SIGUSR1, _experiment_sigusr1_handler)

    # Run experiment suites for each case
    checkpoint_dir = os.path.join(output_dir, "_checkpoints")
    results_list = []
    interrupted = False

    # Optional: run only a single (case, rerun) pair for parallel execution
    only_case = exp_config.get("only_case_index")
    only_rerun = exp_config.get("only_rerun_index")

    for i, learner_params in enumerate(learner_params_list):
        if only_case is not None and i != only_case:
            results_list.append([])  # placeholder
            continue
        print(f"\nRunning case {i+1}: {case_names[i]}")
        # Allow per-case max_epochs override (e.g. direct training running for
        # 2x the curriculum total).
        case_train_params = dict(train_params)
        case_max_epochs = cases[i].get("max_epochs")
        if case_max_epochs is not None:
            case_train_params["max_epochs"] = case_max_epochs
            print(f"  Per-case max_epochs override: {case_max_epochs}")
        results = run_experiment_suite(num_reruns, learner_params, case_train_params,
                                       checkpoint_dir=checkpoint_dir, case_index=i,
                                       wall_state=wall_state,
                                       only_rerun=only_rerun)
        results_list.append(results)
        # If this suite was interrupted (fewer results than expected), stop
        expected = 1 if only_rerun is not None else num_reruns
        if len(results) < expected:
            print(f"\nTraining interrupted during case {i+1}. "
                  f"Re-run the same command to resume.")
            interrupted = True
            break
        # Also check if SIGUSR1 arrived between suites
        if wall_state['deadline'] and time.time() >= wall_state['deadline']:
            print(f"\nWall time expired between cases — stopping after case {i+1}.")
            interrupted = True
            break

    # Restore previous signal handler
    signal.signal(signal.SIGUSR1, prev_handler)

    if interrupted:
        print(f"\nResults so far saved to: {output_dir}")
        _slurm_resubmit()
        sys.exit(1)

    # Save raw results for later re-plotting
    results_path = os.path.join(output_dir, "results.pkl")
    with open(results_path, 'wb') as f:
        pickle.dump({
            'results_list': results_list,
            'case_names': case_names,
            'plot_names': plot_names,
        }, f)
    print(f"Raw results saved to {results_path}")

    # Detect if this is a curriculum experiment (distribution OR target curriculum)
    is_curriculum = any(
        'curriculum_distributions' in lp or 'curriculum_target_functions' in lp
        for lp in learner_params_list
    )

    # When running in parallel-execution mode (only one (case, rerun) per
    # invocation), skip aggregate plotting; the user runs replot_checkpoints.py
    # once all jobs have finished.
    if only_case is not None or only_rerun is not None:
        print(f"\nSkipping aggregate plots (parallel mode: only_case={only_case}, only_rerun={only_rerun}). "
              f"Run replot_checkpoints.py {output_dir} after all (case, rerun) jobs finish.")
        return output_dir

    if is_curriculum and len(results_list) >= 2:
        # Identify direct vs curriculum cases
        # First curriculum found = primary (full curriculum), rest = additional
        direct_idx = None
        curriculum_idx = None
        additional_curriculum_indices = []
        for i, lp in enumerate(learner_params_list):
            is_curr_lp = ('curriculum_distributions' in lp
                          or 'curriculum_target_functions' in lp)
            if is_curr_lp:
                if curriculum_idx is None:
                    curriculum_idx = i
                else:
                    additional_curriculum_indices.append(i)
            else:
                if direct_idx is None:
                    direct_idx = i
        if direct_idx is None:
            direct_idx = 0
        if curriculum_idx is None:
            curriculum_idx = 1

        # Extract d from the curriculum distributions or experiment config
        d_val = None
        for case_cfg in exp_config["cases"]:
            sd = case_cfg.get("sample_distribution", {})
            if isinstance(sd, dict) and sd.get("type") in ("right_curriculum_full", "right_curriculum_skip_k"):
                d_val = sd["d"]
                break
        if d_val is None:
            # Alternating circuit / teacher: extract the native d from the target.
            tf = exp_config.get("target_function", {})
            if tf.get("type") == "alternating_circuit" and "_circuit" in tf:
                d_val = tf["_circuit"].d
            elif tf.get("type") == "teacher_relu" and "_teacher" in tf:
                d_val = tf["_teacher"].d
        if d_val is None:
            # Fallback for target-shift / non-right-curriculum experiments:
            # use n_vars as the dimension (d = n_vars for target-shift).
            d_val = n_vars

        target_expr = target_func.expression

        # Build additional_curricula list for plotting
        additional_colors = [
            {"color_clean": "darkgreen", "color_hinted": "limegreen", "color_train": "darkgreen"},
            {"color_clean": "purple", "color_hinted": "orchid", "color_train": "purple"},
            {"color_clean": "brown", "color_hinted": "sandybrown", "color_train": "brown"},
        ]
        additional_curricula = []
        for j, ac_idx in enumerate(additional_curriculum_indices):
            colors = additional_colors[j % len(additional_colors)]
            additional_curricula.append({
                "label": plot_names[ac_idx],
                "results_list": results_list[ac_idx],
                **colors,
            })

        # Determine number of curriculum stages and label for plots
        lp_cur = learner_params_list[curriculum_idx]
        if 'curriculum_distributions' in lp_cur:
            num_stages_plot = len(lp_cur['curriculum_distributions'])
        elif 'curriculum_target_functions' in lp_cur:
            num_stages_plot = len(lp_cur['curriculum_target_functions'])
        else:
            num_stages_plot = d_val
        curriculum_label = plot_names[curriculum_idx]

        print("\nPlotting curriculum comparison...")
        plot_curriculum_comparison(
            results_list_direct=results_list[direct_idx],
            results_list_curriculum=results_list[curriculum_idx],
            target_expression=target_expr,
            d=d_val,
            output_dir=output_dir,
            compute_accuracy=compute_accuracy,
            additional_curricula=additional_curricula if additional_curricula else None,
            n_vars=n_vars,
            num_stages=num_stages_plot,
            curriculum_label=curriculum_label,
        )

        if not exp_config.get("skip_projection_plots", False):
            print("\nPlotting curriculum projection evolution...")
            learner_direct = BooleanFunctionLearner(**learner_params_list[direct_idx])
            learner_curriculum = BooleanFunctionLearner(**learner_params_list[curriculum_idx])

            plot_curriculum_projection_evolution(
                results_direct=results_list[direct_idx][0],
                results_curriculum=results_list[curriculum_idx][0],
                learner_direct=learner_direct,
                learner_curriculum=learner_curriculum,
                basis_functions_to_plot=basis_functions,
                d=d_val,
                target_expression=target_expr,
                output_dir=output_dir,
                sample_size=test_sample_size
            )
    elif len(results_list) >= 2:
        # Non-curriculum: plot all cases
        print("\nPlotting aggregated results...")

        cases_for_plot = []
        for i in range(len(results_list)):
            learner_i = BooleanFunctionLearner(**learner_params_list[i])
            cases_for_plot.append((results_list[i], learner_i))

        plot_aggregated_training_comparison(
            cases=cases_for_plot,
            title=f"{exp_config['name']} Comparison",
            output_dir=output_dir,
            case_labels=plot_names,
        )

    # Plot projection evolution (for non-curriculum, or additionally for all cases)
    if not is_curriculum and not exp_config.get("skip_projection_plots", False):
        print("\nPlotting projection evolution...")

        for i, (results, learner_params, plot_name) in enumerate(zip(results_list, learner_params_list, plot_names)):
            learner_for_plot = BooleanFunctionLearner(**learner_params)

            plot_projection_evolution(
                results[0],  # Plot for the first run
                learner_for_plot,
                basis_functions_to_plot=basis_functions,
                title=f"Projection Evolution ({plot_name})",
                output_dir=output_dir,
                sample_size=test_sample_size
            )

    # First-layer evolution plot per case (only if tracking was enabled)
    if track_first_layer:
        variable_labels = exp_config.get("variable_labels", None)
        print("\nPlotting first-layer evolution...")
        for i, (results, learner_params, plot_name) in enumerate(zip(results_list, learner_params_list, plot_names)):
            if not results or 'first_layer_weight_history' not in results[0]:
                continue
            learner_for_plot = BooleanFunctionLearner(**learner_params)
            plot_first_layer_evolution(
                results[0],
                learner_for_plot,
                title=f"First Layer Evolution ({plot_name})",
                output_dir=output_dir,
                variable_labels=variable_labels,
            )
    
    # Clean up checkpoint directory on successful completion
    import shutil
    if os.path.exists(checkpoint_dir):
        shutil.rmtree(checkpoint_dir)
        print("Checkpoints cleaned up.")

    print(f"\nExperiment '{exp_config['name']}' completed!")
    print(f"Results saved to {output_dir}/")

    return output_dir


# ========== EXPERIMENT CONFIGURATIONS ==========
# Edit this list to define your experiments

EXPERIMENTS = [
    # {
    #     "name": "Function learning x1*x2*x3*x4*x5+x1*x2*x3+x2+x3",
    #     "n_vars": 12,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "parity",
    #         "expression": "x1*x2*x3*x4*x5+x1*x2*x3+x2+x3"
    #     },
        
    #     "network": {
    #         "depth": 2,
    #         "width": 512,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact"  # "sample" or "exact"
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Shifted Parity Support",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "parity_support",
    #                         "parity_var_indices": [0, 1, 2, 3, 4],  # x1 to x5 (0-indexed)
    #                         "name": "ShiftedParitySupport"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.5, 0.5]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x2*x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5"]
    #},
    # {
    #     "name": "Parity Learning x1*x2*x3*x4*x5",
    #     "n_vars": 12,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "parity",
    #         "expression": "x1*x2*x3*x4*x5"
    #     },
        
    #     "network": {
    #         "depth": 2,
    #         "width": 512,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact"  # "sample" or "exact"
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Shifted Parity Support",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "parity_support",
    #                         "parity_var_indices": [0, 1, 2, 3, 4],  # x1 to x5 (0-indexed)
    #                         "name": "ShiftedParitySupport"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.5, 0.5]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x2*x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5"]
    # },
    
    # {
    #     "name": "Parity Learning x1*x2*x3*x4*x5 with Product Radamacher",
    #     "n_vars": 12,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "parity",
    #         "expression": "x1*x2*x3*x4*x5"
    #     },
        
    #     "network": {
    #         "depth": 2,
    #         "width": 512,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact",  # "sample" or "exact"
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "D' = 1/2*Rad(1-1/n)^n + 1/2*Unif",
    #             "plot_name": "Radamacher Mixture",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "product_radamacher",
    #                         "prob_positive": 0.95,  # For n=20: 1-1/n = 1-1/20 = 0.95
    #                         "name": "Rad(1-1/n)^n"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.5, 0.5]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x2*x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5"]
    # },
    #  {
    #     "name": "Parity Learning x1*x2*x3*x4*x5 with Product Radamacher",
    #     "n_vars": 20,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "parity",
    #         "expression": "x1*x2*x3*x4*x5"
    #     },
        
    #     "network": {
    #         "depth": 2,
    #         "width": 512,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 500,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample",  # "sample" or "exact"
    #         "compute_accuracy": True  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "D' = 1/2*Rad(1-1/n)^n + 1/2*Unif",
    #             "plot_name": "Radamacher Mixture",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "product_radamacher",
    #                         "prob_positive": 0.95,  # For n=20: 1-1/n = 1-1/20 = 0.95
    #                         "name": "Rad(1-1/n)^n"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.5, 0.5]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x2*x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5"],
    #     "max_fourier_basis": 1024
    # },
    
    # {
    #     "name": "2-Sparse Function Learning x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14 with Product Radamacher",
    #     "n_vars": 128,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 5,
        
    #     "target_function": {
    #         "type": "boolean_function",
    #         "expression": "x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14"
    #     },
        
    #     "network": {
    #         "depth": 2,
    #         "width": 1024,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 75,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample",  # "sample" or "exact"
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "D' = RandomRadamacher + 1/2*Unif",
    #             "plot_name": "Radamacher Mixture",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "random_product",
    #                         "bias_range": 0.2,  # Random biases in [-0.1, 0.1]
    #                         "seed": 42,  # Fixed seed for reproducibility
    #                         "name": "RandomProduct_bias0.2"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.8, 0.2]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["x1", "x2*x3*x4*x5*x6*x7*x8",  "x1*x2*x3*x4*x5*x6*x7", "x8*x9*x10*x11*x12*x13*x14", "x1*x2*x3*x11*x12*x13*x14", "x1*x2*x3*x4*x5*x6*x7*x8"],
    #     "max_fourier_basis": 16385
    # },
    # {
    #     "name": "2-Sparse Function Learning x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14 with Product Radamacher",
    #     "n_vars": 128,
    #     "domain": "bipolar",  # "bipolar" or "binary"
    #     "num_reruns": 5,
        
    #     "target_function": {
    #         "type": "boolean_function",
    #         "expression": "x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14"
    #     },
        
    #     "network": {
    #         "depth": 3,
    #         "width": 512,
    #         "learning_rate": 0.05,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
    #         "lr_scheduler_gamma": None       # Optional: LR reduction factor
    #     },
        
    #     "training": {
    #         "max_epochs": 75,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample",  # "sample" or "exact"
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "D' = RandomRadamacher + 1/2*Unif",
    #             "plot_name": "Radamacher Mixture",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "random_product",
    #                         "bias_range": 0.2,  # Random biases in [-0.1, 0.1]
    #                         "seed": 42,  # Fixed seed for reproducibility
    #                         "name": "RandomProduct_bias0.2"
    #                     },
    #                     {
    #                         "type": "uniform"
    #                     }
    #                 ],
    #                 "weights": [0.8, 0.2]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["x1", "x2*x3*x4*x5*x6*x7*x8",  "x1*x2*x3*x4*x5*x6*x7", "x8*x9*x10*x11*x12*x13*x14", "x1*x2*x3*x11*x12*x13*x14", "x1*x2*x3*x4*x5*x6*x7*x8"],
    #     "max_fourier_basis": 16385
    # },
    {
        "name": "2-Sparse Function Learning x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14 with Random Projection",
        "n_vars": 128,
        "domain": "binary",  # "bipolar" or "binary"
        "num_reruns": 3,
        
        "target_function": {
            "type": "boolean_function",
            "expression": "x1*x2*x3*x4*x5*x6*x7+x8*x9*x10*x11*x12*x13*x14"
        },
        
        "network": {
            "depth": 2,
            "width": 2048,
            "learning_rate": 0.05,
            "batch_size": 64,
            "lr_scheduler_step_size": None,  # Optional: steps between LR reductions
            "lr_scheduler_gamma": None       # Optional: LR reduction factor
        },
        
        "training": {
            "max_epochs": 60,
            "test_every": 100,
            "test_sample_size": 4000,
            "computation_mode": "sample",  # "sample" or "exact"
            "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
        },
        
        "cases": [
            {
                "name": "Uniform",
                "sample_distribution": {
                    "type": "uniform"
                }
            },
            {
                "name": "Random Projection Mixture",
                "plot_name": "RandomProj_Mix",
                "sample_distribution": {
                    "type": "mixture",
                    "components": [
                        {
                            "type": "uniform"
                        },
                        {
                            "type": "random_projection",
                            "T": 40,
                            "t": 30,
                            "b": 10,
                            "seed": 42,
                            "name": "RandomProjection_T40_t30_b10"
                        }
                    ],
                    "weights": [0.8, 0.2]
                }
            }
        ],
        
        "basis_functions": ["x1", "x2*x3*x4*x5*x6*x7*x8",  "x1*x2*x3*x4*x5*x6*x7", "x8*x9*x10*x11*x12*x13*x14", "x1*x2*x3*x11*x12*x13*x14"],
        "max_fourier_basis": 16385
    },
    
    {
        "name": "Right Curriculum Learning x1*x2*x3*x4*x5 over 2d+1=11 variables",
        "n_vars": 11,  # 2*d+1 where d=5, so we learn x1*x2*x3*x4*x5
        "domain": "bipolar",
        "num_reruns": 3,

        "target_function": {
            "type": "parity",
            "expression": "x1*x2*x3*x4*x5"  # Target function is x_1*...*x_d where d=5
        },

        "network": {
            "depth": 3,
            "width": 512,
            "learning_rate": 0.01,
            "batch_size": 64,
            "lr_scheduler_step_size": None,
            "lr_scheduler_gamma": None
        },

        "training": {
            "max_epochs": 200,
            "test_every": 200,
            "test_sample_size": 2000,
            "computation_mode": "sample",
            "compute_accuracy": False
        },

        # Evaluate on clean distribution: x_1,...,x_d uniform, everything else zeroed
        "loss_distribution": {
            "type": "right_curriculum",
            "d": 5,
            "curriculum_stage": 5,
            "name": "Clean_d5"
        },

        "cases": [
            {
                "name": "Direct Training (uniform on x1..x5)",
                "plot_name": "Direct",
                "sample_distribution": {
                    "type": "right_curriculum",
                    "d": 5,
                    "curriculum_stage": 5,
                    "name": "Direct_d5"
                }
            },
            {
                "name": "Right Curriculum: 6 stages",
                "plot_name": "Curriculum",
                "sample_distribution": {
                    "type": "right_curriculum_full",
                    "d": 5,
                    "name": "RightCurriculum_d5"
                }
            }
        ],

        "basis_functions": ["1", "x1", "x2", "x3", "x4", "x5", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4", "x1*x2*x3*x4*x5"]
    }
    # {
    #     "name": "Decision Tree Learning",
    #     "n_vars": 12,
    #     "domain": "binary",  # "bipolar" or "binary"
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "and4"  # "and4" or "parity4"
    #     },
        
    #     "network": {
    #         "depth": 3,
    #         "width": 128,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact"
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (50% Uniform + 50% Hamming-4)",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 4,
    #                         "name": "D1_Hamming4"
    #                     }
    #                 ],
    #                 "weights": [0.5, 0.5]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4"]
    # },
    
    # {
    #     "name": "Asymmetric Decision Tree Depth-5 Learning",
    #     "n_vars": 12,
    #     "domain": "binary",  # "bipolar" or "binary"
    #     "num_reruns": 3,  
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "asymmetric5"  # Our new depth-5 asymmetric tree
    #     },
        
    #     "network": {
    #         "depth": 3,
    #         "width": 256,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 200,  # Reduced from 200 for faster testing
    #         "test_every": 100,   # Reduced from 100 for more frequent testing
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact"  # Use sample mode for n_vars=20
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (70% Uniform + 30% Hamming-5)",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 5,
    #                         "name": "Hamming5"
    #                     }
    #                 ],
    #                 "weights": [0.7, 0.3]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x4", "x5", "x1*x2", "x2*x3", "x3*x4", "x4*x5", "x1*x2*x3", "x2*x3*x4", "x3*x4*x5"]
    # },
    # {
    #     "name": "Fixed Depth-5 12-Var Decision Tree Learning",
    #     "n_vars": 12,
    #     "domain": "binary",
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth5_12vars"
    #     },
        
    #     "network": {
    #         "depth": 5,
    #         "width": 512,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 500,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact",
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (70% Uniform + 30% Hamming-5)",
    #             "sample_distrdxibution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 5,
    #                         "name": "Hamming5"
    #                     }
    #                 ],
    #                 "weights": [0.7, 0.3]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x4", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5*x6*x7*x8*x9*x10*x11*x12"]
    # },
    # {
    #     "name": "Fixed Depth-5 12-Var Decision Tree Learning",
    #     "n_vars": 12,
    #     "domain": "binary",
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth5_12vars"
    #     },
        
    #     "network": {
    #         "depth": 5,
    #         "width": 512,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 500,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact",
    #         "compute_accuracy": True  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (70% Uniform + 30% Hamming-5)",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 5,
    #                         "name": "Hamming5"
    #                     }
    #                 ],
    #                 "weights": [0.7, 0.3]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x4", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5*x6*x7*x8*x9*x10*x11*x12"]
    # },
    # {
    #     "name": "Fixed Depth-6 20-Var Decision Tree Learning",
    #     "n_vars": 20,
    #     "domain": "binary",
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth6_20vars"
    #     },
        
    #     "network": {
    #         "depth": 6,
    #         "width": 1024,
    #         "learning_rate": 0.01,
    #         "batch_size": 64
    #     },
        
    #     "training": {
    #         "max_epochs": 750,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample",
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (70% Uniform + 30% Hamming-6)",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 6,
    #                         "name": "Hamming6"
    #                     }
    #                 ],
    #                 "weights": [0.7, 0.3]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x1*x2", "x1*x2*x3"],
    #     "max_fourier_basis": 1024  # Limit Fourier basis functions for memory efficiency
    # },
    # {
    #     "name": "Fixed Depth-6 20-Var Decision Tree Learning",
    #     "n_vars": 20,
    #     "domain": "binary",
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth6_20vars"
    #     },
        
    #     "network": {
    #         "depth": 6,
    #         "width": 1024,
    #         "learning_rate": 0.01,
    #         "batch_size": 64
    #     },
        
    #     "training": {
    #         "max_epochs": 750,
    #         "test_every": 100,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample",
    #         "compute_accuracy": True  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Uniform",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Mixed (70% Uniform + 30% Hamming-6)",
    #             "sample_distribution": {
    #                 "type": "mixture",
    #                 "components": [
    #                     {
    #                         "type": "uniform"
    #                     },
    #                     {
    #                         "type": "hamming_weight",
    #                         "target_weight": 6,
    #                         "name": "Hamming6"
    #                     }
    #                 ],
    #                 "weights": [0.7, 0.3]
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x1*x2", "x1*x2*x3"],
    #     "max_fourier_basis": 1024  # Limit Fourier basis functions for memory efficiency
    # },
    
    # {
    #     "name": "Fixed Depth-3 Decision Tree with Random Product Distribution",
    #     "n_vars": 12,
    #     "domain": "bipolar",  # Using bipolar domain for random product distribution
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth3_12vars"  # Fixed depth 3 decision tree
    #     },
        
    #     "network": {
    #         "depth": 3,
    #         "width": 256,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 50,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact",
    #         "compute_accuracy": False  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Test: Uniform Distribution",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Train: Random Product Distribution",
    #             "sample_distribution": {
    #                 "type": "random_product",
    #                 "bias_range": 0.1,  # Random biases in [-0.1, 0.1]
    #                 "seed": 42,  # Fixed seed for reproducibility
    #                 "name": "RandomProduct_bias0.1"
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5*x6*x7*x8*x9*x10*x11*x12"]
    # },
    # {
    #     "name": "Fixed Depth-3 Decision Tree with Random Product Distribution",
    #     "n_vars": 12,
    #     "domain": "bipolar",  # Using bipolar domain for random product distribution
    #     "num_reruns": 3,
        
    #     "target_function": {
    #         "type": "decision_tree",
    #         "tree_type": "fixed_depth3_12vars"  # Fixed depth 3 decision tree
    #     },
        
    #     "network": {
    #         "depth": 3,
    #         "width": 256,
    #         "learning_rate": 0.01,
    #         "batch_size": 64,
    #         "lr_scheduler_step_size": None,
    #         "lr_scheduler_gamma": None
    #     },
        
    #     "training": {
    #         "max_epochs": 200,
    #         "test_every": 50,
    #         "test_sample_size": 5000,
    #         "computation_mode": "exact",
    #         "compute_accuracy": True  # False = compute error/loss directly, True = compute sign-based accuracy
    #     },
        
    #     "cases": [
    #         {
    #             "name": "Test: Uniform Distribution",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         },
    #         {
    #             "name": "Train: Random Product Distribution",
    #             "sample_distribution": {
    #                 "type": "random_product",
    #                 "bias_range": 0.1,  # Random biases in [-0.1, 0.1]
    #                 "seed": 42,  # Fixed seed for reproducibility
    #                 "name": "RandomProduct_bias0.1"
    #             }
    #         }
    #     ],
        
    #     "basis_functions": ["1", "x1", "x2", "x3", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4*x5*x6*x7*x8*x9*x10*x11*x12"]
    # }
    
    # Add more experiments here as needed...
    
    # {
    #     "name": "Your Custom Experiment",
    #     "n_vars": 6,
    #     "domain": "bipolar",
    #     "num_reruns": 5,
    #     
    #     "target_function": {
    #         "type": "parity",
    #         "expression": "x1*x2*x3"
    #     },
    #     
    #     "network": {
    #         "depth": 2,
    #         "width": 256,
    #         "learning_rate": 0.02,
    #         "batch_size": 32
    #     },
    #     
    #     "training": {
    #         "max_epochs": 1000,
    #         "test_every": 50,
    #         "test_sample_size": 5000,
    #         "computation_mode": "sample"
    #     },
    #     
    #     "cases": [
    #         {
    #             "name": "Case A",
    #             "sample_distribution": {
    #                 "type": "uniform"
    #             }
    #         }
    #     ],
    #     
    #     "basis_functions": ["1", "x1", "x2", "x1*x2", "x1*x2*x3"]
    # }
    ]


def main():
    parser = argparse.ArgumentParser(description="Run unified boolean function learning experiments.")
    parser.add_argument('--experiment', type=str, default=None,
                        help='Run specific experiment by name (default: run all experiments)')
    parser.add_argument('--list', action='store_true',
                        help='List all available experiments')
    args = parser.parse_args()

    warnings.filterwarnings('ignore', category=UserWarning, module='torch.nn.modules.transformer')
    
    if args.list:
        print("Available experiments:")
        for i, exp in enumerate(EXPERIMENTS):
            print(f"  {i+1}. {exp['name']}")
        return
    
    start_time = time.time()
    
    if args.experiment:
        # Run specific experiment by name
        target_experiments = [exp for exp in EXPERIMENTS if exp['name'] == args.experiment]
        if not target_experiments:
            print(f"Error: Experiment '{args.experiment}' not found.")
            print("Available experiments:")
            for exp in EXPERIMENTS:
                print(f"  - {exp['name']}")
            return
        experiments_to_run = target_experiments
    else:
        # Run all experiments
        experiments_to_run = EXPERIMENTS
    
    print(f"Running {len(experiments_to_run)} experiment(s)...")
    output_dirs = []
    
    for exp_config in experiments_to_run:
        try:
            output_dir = run_single_experiment(exp_config)
            output_dirs.append(output_dir)
        except Exception as e:
            print(f"Error running experiment '{exp_config['name']}': {e}")
            continue
    
    end_time = time.time()
    print(f"\n{'='*60}")
    print(f"ALL EXPERIMENTS COMPLETED!")
    print(f"Total time: {end_time - start_time:.2f} seconds")
    print(f"Results saved to:")
    for output_dir in output_dirs:
        print(f"  - {output_dir}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
