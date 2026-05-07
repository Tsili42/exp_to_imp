"""Aggregate plots for the C2 curriculum-vs-mixture sweeps.

Three variants differ only in model_type / padded_input:
    padded  : gpt2,     padded_input=True   (submit_c2_mixture.slurm,           job 1965096)
    unpad   : gpt2,     padded_input=False  (submit_c2_mixture_unpadded.slurm,  job 1968239)
    neox    : gpt_neox, padded_input=False  (submit_c2_mixture_neox.slurm,      job 1968240)

Each is a 3 T x 7 curr_type x 5 seed = 105 grid. Plots are written to
    results_exp_to_imp_post_summer/<date>/<variant>/

Run:
    python plot_c2_mixture.py [--variant {padded,unpad,neox,all}] [--date YYYY-MM-DD]
"""
import argparse
import datetime as _dt
import itertools
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

ROOT = "results_exp_to_imp_post_summer/new_format_q0_Cn_uniform_dist/task_full_C2"
DEFAULT_ITERS = 50000
STEP = 500  # 101 checkpoints across iters
OOD_PS = [0.2, 0.4, 0.6, 0.8]
TS = [10, 15, 20]
CURR_TYPES = ["none", "left", "right", "linear_composition",
              "mix_left", "mix_right", "mix_linear"]
SEEDS = [42, 43, 44, 45, 46]
TEMPS = [0.0, 1.0]

CURR_COLORS = {
    "none": "#888888",
    "left": "#1f77b4",
    "right": "#2ca02c",
    "linear_composition": "#9467bd",
    "mix_left": "#ff7f0e",
    "mix_right": "#d62728",
    "mix_linear": "#8c564b",
}

CURR_LINESTYLES = {
    "none": "-",
    "left": "-",
    "right": "-",
    "linear_composition": "-",
    "mix_left": "--",
    "mix_right": ":",
    "mix_linear": "-.",
}


def _is_mix(curr: str) -> bool:
    return curr.startswith("mix_")


# Each variant declares model_type and a list of trailing path segments to append
# after seed. Segments may depend on curr_type via a callable.
VARIANTS = {
    "padded": {"model_type": "gpt2",
               "leaf": lambda c: ["padded_input_no_pred_last_finetune_True"]},
    "unpad":  {"model_type": "gpt2",
               "leaf": lambda c: []},
    "neox":   {"model_type": "gpt_neox",
               "leaf": lambda c: []},
    # 2026-05-04 sweeps:
    # c2_bu_hint: all 7 curr_types, hint_length=True, batch-uniform / hard removal.
    "hint_bu": {"model_type": "gpt2",
                "leaf": lambda c: ["hint_length_True"]},
    # c2_eos_pad_hint mix_* + c2_bu_hint non-mix: hint with EOS-pad mixture flavor.
    "hint_eos": {"model_type": "gpt2",
                 "leaf": lambda c: (["mix_eos_pad_True", "hint_length_True"]
                                    if _is_mix(c) else ["hint_length_True"])},
    # c2_eos_pad mix_* + existing unpad non-mix: hint-free EOS-pad mixture flavor.
    "unhint_eos": {"model_type": "gpt2",
                   "leaf": lambda c: (["mix_eos_pad_True"] if _is_mix(c) else [])},
    # 2026-05-05 sweeps (mix-only, 100k iters):
    # c2_bu_hint_mix: hint, hard removal, mixtures only.
    "hint_bu_100k": {"model_type": "gpt2", "iters": 100000,
                     "leaf": lambda c: ["hint_length_True"]},
    # c2_eos_pad_hint (resubmitted at 100k): hint, EOS-pad mixture, mixtures only.
    "hint_eos_100k": {"model_type": "gpt2", "iters": 100000,
                      "leaf": lambda c: ["mix_eos_pad_True", "hint_length_True"]},
}


def run_dir(T: int, curr_type: str, seed: int, variant: str) -> str:
    v = VARIANTS[variant]
    iters = v.get("iters", DEFAULT_ITERS)
    parts = [
        ROOT,
        f"T_{T}", "depth_4", "d_embd_256", "n_heads_8", "mpl_width_None",
        "lr_0.0003", "B_128", f"iters_{iters}",
        f"curr_type_{curr_type}", "step_size_1", "curr_alpha_0.0",
        "threshold_None", "reset_optimizer_True", "reduce_lr_False",
        f"model_type_{v['model_type']}", f"seed_{seed}",
    ]
    parts.extend(v["leaf"](curr_type))
    return os.path.join(*parts)


def load_run(T: int, curr_type: str, seed: int, variant: str) -> Optional[dict]:
    d = run_dir(T, curr_type, seed, variant)
    acc_p = os.path.join(d, "acc.npy")
    ood_p = os.path.join(d, "ood_acc.npy")
    len_p = os.path.join(d, "lengths.npy")
    pst_p = os.path.join(d, "per_stage_acc.npy")
    sv_p = os.path.join(d, "stage_visits.npy")
    if not (os.path.exists(acc_p) and os.path.exists(ood_p)):
        return None
    acc = np.load(acc_p, allow_pickle=True).item()
    ood = np.load(ood_p)
    out = {
        "iid": {t: np.asarray(acc[t]) for t in TEMPS if t in acc},
        "ood": ood,  # shape (len(OOD_PS), n_steps)
    }
    if os.path.exists(len_p):
        lens = np.load(len_p, allow_pickle=True).item()
        # Per-checkpoint mean over the 5*B eval samples.
        out["len"] = {t: np.asarray(lens[t]).mean(axis=1)
                      for t in TEMPS if t in lens}
    if os.path.exists(pst_p):
        pst = np.load(pst_p, allow_pickle=True).item()
        out["per_stage_acc"] = {int(s): np.asarray(v) for s, v in pst.items()}
    if os.path.exists(sv_p):
        sv = np.load(sv_p, allow_pickle=True).item()
        out["stage_visits"] = {int(s): int(v) for s, v in sv.items()}
    return out


def aggregate(variant: str) -> Tuple[Dict, List[Tuple[int, str, int]]]:
    """Returns (data, missing). data[(T, curr)] = {'iid': {temp: (mean, std)}, 'ood': (mean, std)}"""
    data: Dict = {}
    missing: List[Tuple[int, str, int]] = []
    for T, curr in itertools.product(TS, CURR_TYPES):
        iid_runs = {t: [] for t in TEMPS}
        len_runs = {t: [] for t in TEMPS}
        ood_runs: List[np.ndarray] = []
        psa_runs: Dict[int, List[np.ndarray]] = {}
        sv_runs: Dict[int, List[int]] = {}
        for seed in SEEDS:
            r = load_run(T, curr, seed, variant)
            if r is None:
                missing.append((T, curr, seed))
                continue
            for t in TEMPS:
                if t in r["iid"]:
                    iid_runs[t].append(r["iid"][t])
            if "len" in r:
                for t in TEMPS:
                    if t in r["len"]:
                        len_runs[t].append(r["len"][t])
            ood_runs.append(r["ood"])
            for s, v in r.get("per_stage_acc", {}).items():
                psa_runs.setdefault(s, []).append(v)
            for s, v in r.get("stage_visits", {}).items():
                sv_runs.setdefault(s, []).append(v)
        if not ood_runs:
            continue
        # Stack on shortest length, defensive against any rerun-length drift.
        def _stack(arrs: List[np.ndarray]) -> np.ndarray:
            n = min(a.shape[-1] for a in arrs)
            return np.stack([a[..., :n] for a in arrs], axis=0)

        entry = {"n_seeds": len(ood_runs), "iid": {}, "len": {}}
        for t in TEMPS:
            if iid_runs[t]:
                stk = _stack(iid_runs[t])
                entry["iid"][t] = (stk.mean(0), stk.std(0))
            if len_runs[t]:
                stk = _stack(len_runs[t])
                entry["len"][t] = (stk.mean(0), stk.std(0))
        ood_stk = _stack(ood_runs)  # (n_seeds, n_p, n_steps)
        entry["ood"] = (ood_stk.mean(0), ood_stk.std(0))
        if psa_runs:
            psa_summary = {}
            for s, lst in psa_runs.items():
                stk = _stack(lst)  # (n_seeds, n_steps)
                psa_summary[s] = (stk.mean(0), stk.std(0))
            entry["per_stage_acc"] = psa_summary
        if sv_runs:
            sv_summary = {}
            for s, lst in sv_runs.items():
                arr = np.asarray(lst, dtype=float)
                sv_summary[s] = (arr.mean(), arr.std())
            entry["stage_visits"] = sv_summary
        data[(T, curr)] = entry
    return data, missing


def _x_axis(n_points: int, iters: int = DEFAULT_ITERS) -> np.ndarray:
    # Checkpoints recorded every STEP iters, with index 0 = before training.
    return np.arange(n_points) * (iters / max(n_points - 1, 1))


def plot_iid_curves(data: Dict, out_dir: str, temp: float, variant: str) -> str:
    iters = VARIANTS[variant].get("iters", DEFAULT_ITERS)
    fig, axes = plt.subplots(1, len(TS), figsize=(5.2 * len(TS), 4.2), sharey=True)
    for ax, T in zip(axes, TS):
        for curr in CURR_TYPES:
            entry = data.get((T, curr))
            if entry is None or temp not in entry["iid"]:
                continue
            mean, std = entry["iid"][temp]
            x = _x_axis(len(mean), iters)
            color = CURR_COLORS[curr]
            ls = CURR_LINESTYLES[curr]
            ax.plot(x, mean, color=color, label=curr, linewidth=1.8, linestyle=ls)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)
        ax.set_title(f"T={T}")
        ax.set_xlabel("training iters")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"IID accuracy (temp={temp})")
    axes[-1].legend(loc="lower right", fontsize=8, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: IID accuracy over training, temp={temp} (mean +/- std over 5 seeds)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"iid_acc_temp{temp:g}.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_iid_lengths(data: Dict, out_dir: str, temp: float, variant: str) -> Optional[str]:
    """Train iters vs mean generated answer length (proxy for CoT internalization).

    The metric is `pred_positions - T` (clamped >=0): position of the first
    generated EOS measured from the end of the input prompt. A model that has
    fully internalized CoT outputs `<answer><EOS>` only, so this saturates near 2.
    Larger values mean visible CoT is still being emitted.
    """
    has_any = any("len" in entry and temp in entry["len"] for entry in data.values())
    if not has_any:
        return None
    iters = VARIANTS[variant].get("iters", DEFAULT_ITERS)
    fig, axes = plt.subplots(1, len(TS), figsize=(5.2 * len(TS), 4.2), sharey=True)
    for ax, T in zip(axes, TS):
        for curr in CURR_TYPES:
            entry = data.get((T, curr))
            if entry is None or temp not in entry.get("len", {}):
                continue
            mean, std = entry["len"][temp]
            x = _x_axis(len(mean), iters)
            color = CURR_COLORS[curr]
            ls = CURR_LINESTYLES[curr]
            ax.plot(x, mean, color=color, label=curr, linewidth=1.8, linestyle=ls)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)
        ax.axhline(2.0, color="k", linewidth=0.8, linestyle=":", alpha=0.5)
        ax.set_title(f"T={T}")
        ax.set_xlabel("training iters")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(f"mean generated length (temp={temp})")
    axes[-1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: generated answer length over training, temp={temp} "
                 f"(mean +/- std over 5 seeds; dotted line = answer-only target)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"iid_gen_length_temp{temp:g}.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_ood_curves(data: Dict, out_dir: str, variant: str) -> str:
    iters = VARIANTS[variant].get("iters", DEFAULT_ITERS)
    fig, axes = plt.subplots(len(TS), len(OOD_PS),
                             figsize=(4.2 * len(OOD_PS), 3.4 * len(TS)),
                             sharex=True, sharey=True)
    for i, T in enumerate(TS):
        for j, p in enumerate(OOD_PS):
            ax = axes[i, j]
            for curr in CURR_TYPES:
                entry = data.get((T, curr))
                if entry is None:
                    continue
                ood_mean, ood_std = entry["ood"]
                if j >= ood_mean.shape[0]:
                    continue
                mean = ood_mean[j]
                std = ood_std[j]
                x = _x_axis(len(mean), iters)
                color = CURR_COLORS[curr]
                ls = CURR_LINESTYLES[curr]
                ax.plot(x, mean, color=color, label=curr, linewidth=1.6, linestyle=ls)
                ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.10)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.set_title(f"OOD p={p}")
            if j == 0:
                ax.set_ylabel(f"T={T}\nOOD acc")
            if i == len(TS) - 1:
                ax.set_xlabel("training iters")
    axes[0, -1].legend(loc="lower right", fontsize=7, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: OOD accuracy over training (mean +/- std over 5 seeds)")
    fig.tight_layout()
    out = os.path.join(out_dir, "ood_acc_curves.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_ood_final(data: Dict, out_dir: str, variant: str) -> str:
    """Final-step OOD accuracy as a function of OOD probability, one panel per T."""
    fig, axes = plt.subplots(1, len(TS), figsize=(5.2 * len(TS), 4.2), sharey=True)
    for ax, T in zip(axes, TS):
        for curr in CURR_TYPES:
            entry = data.get((T, curr))
            if entry is None:
                continue
            ood_mean, ood_std = entry["ood"]
            final_mean = ood_mean[:, -1]
            final_std = ood_std[:, -1]
            color = CURR_COLORS[curr]
            ls = CURR_LINESTYLES[curr]
            ax.errorbar(OOD_PS, final_mean, yerr=final_std,
                        color=color, marker="o", linewidth=1.8, linestyle=ls,
                        capsize=3, label=curr)
        ax.set_title(f"T={T}")
        ax.set_xlabel("OOD p")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Final-step OOD accuracy")
    axes[-1].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: Final OOD accuracy vs. p (mean +/- std over 5 seeds)")
    fig.tight_layout()
    out = os.path.join(out_dir, "ood_acc_final.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


MIX_CURRS = ["mix_left", "mix_right", "mix_linear"]


def plot_per_stage_acc(data: Dict, out_dir: str, variant: str) -> Optional[str]:
    """Final-checkpoint per-stage accuracy for mixture curricula."""
    has_any = any("per_stage_acc" in data.get((T, c), {})
                  for T in TS for c in MIX_CURRS)
    if not has_any:
        return None
    fig, axes = plt.subplots(1, len(TS), figsize=(5.6 * len(TS), 4.2), sharey=True)
    if len(TS) == 1:
        axes = [axes]
    width = 0.27
    for ax, T in zip(axes, TS):
        stages = list(range(1, T + 1))
        x = np.arange(len(stages))
        for i, curr in enumerate(MIX_CURRS):
            entry = data.get((T, curr))
            if entry is None or "per_stage_acc" not in entry:
                continue
            psa = entry["per_stage_acc"]
            means = np.array([psa[s][0][-1] if s in psa else np.nan for s in stages])
            stds = np.array([psa[s][1][-1] if s in psa else 0.0 for s in stages])
            ax.bar(x + (i - 1) * width, means, width=width, yerr=stds,
                   color=CURR_COLORS[curr], label=curr, capsize=2,
                   error_kw={"linewidth": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in stages])
        ax.set_title(f"T={T}")
        ax.set_xlabel("mixture stage")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Final per-stage accuracy")
    axes[-1].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: final per-stage accuracy "
                 f"(mean +/- std over {len(SEEDS)} seeds)")
    fig.tight_layout()
    out = os.path.join(out_dir, "per_stage_acc_final.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_stage_visits(data: Dict, out_dir: str, variant: str) -> Optional[str]:
    """How many training samples each mixture stage was drawn for, per (T, curr)."""
    has_any = any("stage_visits" in data.get((T, c), {})
                  for T in TS for c in MIX_CURRS)
    if not has_any:
        return None
    fig, axes = plt.subplots(1, len(TS), figsize=(5.6 * len(TS), 4.2), sharey=False)
    if len(TS) == 1:
        axes = [axes]
    width = 0.27
    for ax, T in zip(axes, TS):
        stages = list(range(1, T + 1))
        x = np.arange(len(stages))
        for i, curr in enumerate(MIX_CURRS):
            entry = data.get((T, curr))
            if entry is None or "stage_visits" not in entry:
                continue
            sv = entry["stage_visits"]
            means = np.array([sv[s][0] if s in sv else np.nan for s in stages])
            stds = np.array([sv[s][1] if s in sv else 0.0 for s in stages])
            ax.bar(x + (i - 1) * width, means, width=width, yerr=stds,
                   color=CURR_COLORS[curr], label=curr, capsize=2,
                   error_kw={"linewidth": 0.8})
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in stages])
        ax.set_title(f"T={T}")
        ax.set_xlabel("mixture stage")
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("# training samples drawn")
    axes[-1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.suptitle(f"C2 [{variant}] sweep: stage-visit histogram "
                 f"(mean +/- std over {len(SEEDS)} seeds)")
    fig.tight_layout()
    out = os.path.join(out_dir, "stage_visits.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def run_variant(variant: str, date: str) -> List[str]:
    out_dir = os.path.join("results_exp_to_imp_post_summer", date, variant)
    os.makedirs(out_dir, exist_ok=True)

    data, missing = aggregate(variant)
    print(f"[{variant}] Loaded {len(data)} (T, curr_type) groups; {len(missing)} missing seeds.")
    if missing:
        for T, curr, seed in missing:
            print(f"  MISSING: T={T} curr={curr} seed={seed}")

    paths = []
    for temp in TEMPS:
        paths.append(plot_iid_curves(data, out_dir, temp, variant))
        p = plot_iid_lengths(data, out_dir, temp, variant)
        if p is not None:
            paths.append(p)
    paths.append(plot_ood_curves(data, out_dir, variant))
    paths.append(plot_ood_final(data, out_dir, variant))
    p = plot_per_stage_acc(data, out_dir, variant)
    if p is not None:
        paths.append(p)
    p = plot_stage_visits(data, out_dir, variant)
    if p is not None:
        paths.append(p)
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="all", choices=list(VARIANTS) + ["all"],
                        help="Which sweep to plot (default: all)")
    parser.add_argument("--date", default=_dt.date.today().isoformat(),
                        help="Date stamp for the output folder (default: today)")
    args = parser.parse_args()

    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    all_paths: List[str] = []
    for v in variants:
        all_paths.extend(run_variant(v, args.date))

    print("\nWrote plots:")
    for p in all_paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
