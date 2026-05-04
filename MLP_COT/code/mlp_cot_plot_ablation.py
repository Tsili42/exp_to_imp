#!/usr/bin/env python3
"""
Render Direct vs Curriculum vs 2-Stage Ablation comparison plots by combining
results from a "regular" right-curriculum experiment dir (cases: Direct,
Curriculum) with a "2-stage ablation" experiment dir (single case: 2-Stage).

The two source dirs are independent on disk and were produced by separate
SLURM sweeps (the regular sweep uses `submit_right_curriculum_d25_t12_v2.slurm`
without `--two-stage-only`; the ablation sweep uses
`submit_right_curriculum_d25_t12_v2_2stage.slurm` with `--two-stage-only` set).

This script does NOT modify either source directory. It writes new plots to
either a per-pair "ablation_plots/" subdirectory inside the regular dir, or
to a user-specified --output-dir.

Usage:
    # Single pair, explicit dirs:
    python mlp_cot_plot_ablation.py PAIR \
        results-mlp-cot/2026-04-27/<orig_dir> \
        results-mlp-cot/2026-05-02/<abl_dir>

    # Auto-pair every (domain, hint_mode, EPOCHS_PER_STAGE) cell across two roots:
    python mlp_cot_plot_ablation.py AUTO \
        --orig-root results-mlp-cot/2026-04-27 \
        --abl-root  results-mlp-cot/2026-05-02
"""

import argparse
import glob
import io
import json
import os
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import torch

from boolean_function_learning import (
    BooleanDistribution,
    BooleanFunctionLearner,
    plot_curriculum_comparison,
)
from run_experiments import create_target_function, create_distribution


# ---------------------------------------------------------------------------
# Pickle helper (mirrors replot_checkpoints.py): allow loading on CPU even if
# the original was saved on a GPU machine.
# ---------------------------------------------------------------------------
class _CPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def _load_pkl(path: str):
    with open(path, "rb") as f:
        return _CPUUnpickler(f).load()


# ---------------------------------------------------------------------------
# Loading per-(case, rerun) results from _checkpoints/.
# ---------------------------------------------------------------------------
def _load_case_runs(experiment_dir: str, case_index: int) -> List[Dict]:
    """Return list of result dicts for one case (one entry per rerun).

    Reads `_checkpoints/result_case<case_index>_run*.pkl` files. The list is
    sorted by run index. Empty list if the case has no completed reruns.
    """
    ckpt_dir = os.path.join(experiment_dir, "_checkpoints")
    if not os.path.isdir(ckpt_dir):
        return []
    paths = sorted(
        glob.glob(os.path.join(ckpt_dir, f"result_case{case_index}_run*.pkl")),
        key=lambda p: int(os.path.basename(p).split("_run")[1].split(".")[0]),
    )
    return [_load_pkl(p) for p in paths]


def _load_params(experiment_dir: str) -> Dict:
    params_path = os.path.join(experiment_dir, "parameters.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"{params_path} not found")
    with open(params_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Pair-key extraction. Two dirs match iff they agree on (domain, removed_hint_mode,
# EPOCHS_PER_STAGE, num_stages, target_expression). EPOCHS_PER_STAGE is recovered
# as training.max_epochs / num_stages on the regular run; on the ablation run the
# top-level training.max_epochs is *also* T_c (= EPOCHS_PER_STAGE * num_stages),
# because the per-case `max_epochs: 2*T_c` override only applies inside the case.
# ---------------------------------------------------------------------------
def _pair_key(experiment_dir: str) -> Tuple:
    p = _load_params(experiment_dir)
    ec = p["experiment_config"]
    domain = ec["domain"]
    ld = ec.get("loss_distribution", {})
    hint_mode = ld.get("removed_hint_mode", "neutral")
    num_stages = ld.get("curriculum_stage", 0) + 1  # last stage idx + 1
    # Prefer num_stages from a curriculum case if present.
    for case in ec.get("cases", []):
        sd = case.get("sample_distribution", {})
        if sd.get("type") in ("right_curriculum_full",):
            num_stages = sd.get("num_stages", num_stages)
            break
        if sd.get("type") == "right_curriculum_two_stage":
            # last_stage = num_stages - 1 in the ablation config.
            num_stages = sd.get("last_stage", num_stages - 1) + 1
            break
    total_epochs = ec["training"]["max_epochs"]
    if num_stages > 0:
        epochs_per_stage = total_epochs // num_stages
    else:
        epochs_per_stage = total_epochs

    target = ec.get("target_function", {})
    if target.get("type") == "parity":
        target_id = ("parity", target.get("expression"))
    elif target.get("type") == "mod2_parity":
        target_id = ("mod2_parity", tuple(target.get("parity_indices", [])))
    else:
        target_id = (target.get("type"), target.get("expression"))

    return (domain, hint_mode, epochs_per_stage, num_stages, target_id)


def _is_ablation_dir(experiment_dir: str) -> bool:
    """Detect dirs produced by --two-stage-only by checking the cases list."""
    try:
        ec = _load_params(experiment_dir)["experiment_config"]
    except FileNotFoundError:
        return False
    cases = ec.get("cases", [])
    return (
        len(cases) == 1
        and cases[0].get("sample_distribution", {}).get("type") == "right_curriculum_two_stage"
    )


# ---------------------------------------------------------------------------
# Plotting one pair.
# ---------------------------------------------------------------------------
def plot_pair(
    orig_dir: str,
    abl_dir: str,
    output_dir: Optional[str] = None,
    abl_label: str = "2-Stage",
) -> str:
    """Render a 3-line comparison plot from one (orig, ablation) pair.

    Direct (case 0) and Curriculum (case 1) come from `orig_dir`; the 2-Stage
    Ablation case (case 0 of the ablation run) is added via
    `plot_curriculum_comparison`'s `additional_curricula` mechanism.

    Returns the directory the plot was written to.
    """
    orig_params = _load_params(orig_dir)
    abl_params = _load_params(abl_dir)

    if not _is_ablation_dir(abl_dir):
        raise ValueError(
            f"{abl_dir} does not look like a 2-stage ablation dir "
            f"(expected single case with sample_distribution.type='right_curriculum_two_stage')"
        )

    direct_runs = _load_case_runs(orig_dir, 0)
    curriculum_runs = _load_case_runs(orig_dir, 1)
    ablation_runs = _load_case_runs(abl_dir, 0)

    if not direct_runs:
        raise RuntimeError(f"{orig_dir}: no case 0 (Direct) runs found")
    if not curriculum_runs:
        raise RuntimeError(f"{orig_dir}: no case 1 (Curriculum) runs found")
    if not ablation_runs:
        raise RuntimeError(f"{abl_dir}: no case 0 (2-Stage Ablation) runs found")

    ec = orig_params["experiment_config"]
    target_func = create_target_function(ec["target_function"], ec["n_vars"], ec["domain"])

    # Recover d (data dim) and num_stages from the curriculum case in orig.
    d_val = None
    num_stages_val = None
    for case in ec.get("cases", []):
        sd = case.get("sample_distribution", {})
        if sd.get("type") == "right_curriculum_full":
            d_val = sd.get("d")
            num_stages_val = sd.get("num_stages")
            break
    if d_val is None:
        d_val = ec["n_vars"] // 2  # fallback

    if output_dir is None:
        output_dir = os.path.join(orig_dir, "ablation_plots")
    os.makedirs(output_dir, exist_ok=True)

    additional = [{
        "label": abl_label,
        "results_list": ablation_runs,
        "color_clean": "darkorange",
        "color_hinted": "navajowhite",
        "color_train": "darkorange",
    }]

    target_expr = getattr(target_func, "expression", None) or str(target_func)

    print(f"[pair] orig: {orig_dir}")
    print(f"[pair] abl : {abl_dir}")
    print(f"       direct={len(direct_runs)} runs, curriculum={len(curriculum_runs)} runs, "
          f"ablation={len(ablation_runs)} runs, d={d_val}, num_stages={num_stages_val}")

    plot_curriculum_comparison(
        results_list_direct=direct_runs,
        results_list_curriculum=curriculum_runs,
        target_expression=target_expr,
        d=d_val,
        output_dir=output_dir,
        compute_accuracy=ec["training"].get("compute_accuracy", False),
        additional_curricula=additional,
        n_vars=ec["n_vars"],
        num_stages=num_stages_val,
    )

    print(f"       wrote plots to {output_dir}/")
    return output_dir


# ---------------------------------------------------------------------------
# Auto-pair across two date roots.
# ---------------------------------------------------------------------------
def auto_pair(orig_root: str, abl_root: str, output_root: Optional[str] = None) -> List[Tuple[str, str, str]]:
    """For every (orig, abl) pair sharing a pair-key, render a plot.

    Returns list of (orig_dir, abl_dir, plot_dir).
    """
    if not os.path.isdir(orig_root):
        raise FileNotFoundError(orig_root)
    if not os.path.isdir(abl_root):
        raise FileNotFoundError(abl_root)

    orig_dirs = [
        os.path.join(orig_root, d) for d in sorted(os.listdir(orig_root))
        if os.path.isdir(os.path.join(orig_root, d))
        and os.path.exists(os.path.join(orig_root, d, "parameters.json"))
        and not _is_ablation_dir(os.path.join(orig_root, d))
    ]
    abl_dirs = [
        os.path.join(abl_root, d) for d in sorted(os.listdir(abl_root))
        if os.path.isdir(os.path.join(abl_root, d))
        and os.path.exists(os.path.join(abl_root, d, "parameters.json"))
        and _is_ablation_dir(os.path.join(abl_root, d))
    ]

    print(f"[auto] {len(orig_dirs)} regular dirs in {orig_root}")
    print(f"[auto] {len(abl_dirs)} ablation dirs in {abl_root}")

    orig_by_key: Dict[Tuple, str] = {}
    for d in orig_dirs:
        try:
            orig_by_key.setdefault(_pair_key(d), d)
        except Exception as e:
            print(f"[auto] skipping orig {d}: {e}")

    matched: List[Tuple[str, str, str]] = []
    unmatched_abl: List[str] = []
    for ab in abl_dirs:
        try:
            key = _pair_key(ab)
        except Exception as e:
            print(f"[auto] skipping abl {ab}: {e}")
            continue
        orig = orig_by_key.get(key)
        if orig is None:
            unmatched_abl.append(ab)
            continue
        if output_root is not None:
            cell_name = "_".join(str(x) for x in key[:3])  # domain_hintmode_eps
            out_dir = os.path.join(output_root, cell_name)
        else:
            out_dir = None
        try:
            plot_dir = plot_pair(orig, ab, output_dir=out_dir)
            matched.append((orig, ab, plot_dir))
        except Exception as e:
            print(f"[auto] FAILED pair (orig={orig}, abl={ab}): {e}")

    print()
    print(f"[auto] matched {len(matched)} pairs")
    if unmatched_abl:
        print(f"[auto] {len(unmatched_abl)} ablation dirs had no matching regular dir:")
        for ab in unmatched_abl:
            print(f"  - {ab}  key={_pair_key(ab)}")
    unmatched_orig = [d for d, k in [(d, _pair_key(d)) for d in orig_dirs]
                      if not any(k == _pair_key(ab) for ab in abl_dirs if os.path.exists(ab))]
    if unmatched_orig:
        print(f"[auto] {len(unmatched_orig)} regular dirs had no matching ablation dir:")
        for d in unmatched_orig:
            print(f"  - {d}")
    return matched


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_pair = sub.add_parser("PAIR", help="Plot a single explicit (orig_dir, abl_dir) pair")
    p_pair.add_argument("orig_dir", help="Regular run dir (cases: Direct, Curriculum)")
    p_pair.add_argument("abl_dir", help="2-stage ablation run dir (case: 2-Stage)")
    p_pair.add_argument("--output-dir", default=None,
                        help="Where to write plots. Default: <orig_dir>/ablation_plots/")
    p_pair.add_argument("--label", default="2-Stage",
                        help="Plot label for the ablation curve (default: '2-Stage')")

    p_auto = sub.add_parser("AUTO", help="Pair every cell across two date roots and plot")
    p_auto.add_argument("--orig-root", required=True,
                        help="e.g. results-mlp-cot/2026-04-27")
    p_auto.add_argument("--abl-root", required=True,
                        help="e.g. results-mlp-cot/2026-05-02")
    p_auto.add_argument("--output-root", default=None,
                        help="If set, write each pair's plots to <output-root>/<domain>_<hintmode>_<eps>/. "
                             "Default: write into each orig_dir/ablation_plots/.")

    args = parser.parse_args(argv)

    if args.mode == "PAIR":
        plot_pair(args.orig_dir, args.abl_dir, output_dir=args.output_dir, abl_label=args.label)
    elif args.mode == "AUTO":
        auto_pair(args.orig_root, args.abl_root, output_root=args.output_root)
    else:
        parser.error(f"Unknown mode {args.mode}")


if __name__ == "__main__":
    main()
