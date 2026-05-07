"""Driver for the C2 mixture EOS-padding sweep WITH explicit length-hint tokens.

Mirror of launch_c2_mixture_eos_pad.py (option ii flavor B: per-sample
mixture stage, EOS-padded, loss-masked) but with hint_length=True. Each
training sample carries its natural answer-length hint at position T+1;
at test we override to test_hint_value=2 (final-state-only, internalization
probe).

Non-mixture comparisons with hint live in launch_c2_batch_uniform_hint.py
and are not duplicated here.

Grid: 3 T x 3 mix curr_types x 5 seeds = 45 configs.

Usage:
    python launch_c2_mixture_eos_pad_hint.py <sweep_step>
    python launch_c2_mixture_eos_pad_hint.py --print
    python launch_c2_mixture_eos_pad_hint.py --count
"""
import itertools
import sys

GRID = {
    'task':       ['full_C2'],
    'T':          [10, 15, 20],
    'depth':      [4],
    'd_embd':     [256],
    'n_heads':    [8],
    'mpl_width':  [None],
    'lr':         [3e-4],
    'B':          [128],
    'iters':      [100000],
    'curr_type':  ['mix_left', 'mix_right', 'mix_linear'],
    'step_size':  [1],
    'curr_alpha': [0.0],
    'threshold':  [None],
    'reset_optimizer': [True],
    'reduce_lr':  [False],
    'model_type': ['gpt2'],
    'seed':       [42, 43, 44, 45, 46],
    'reinit_MLP': [False],
    'reinit_attn':[False],
    'padded_input_no_pred_last_finetune': [False],
    'mix_eos_pad': [True],
    'hint_length': [True],
    'test_hint_value': [2],
}

CONFIGS = [dict(zip(GRID.keys(), values)) for values in itertools.product(*GRID.values())]
N_CONFIGS = len(CONFIGS)


def build_config(sweep_step: int) -> dict:
    if not (1 <= sweep_step <= N_CONFIGS):
        raise ValueError(f"sweep_step {sweep_step} out of range [1, {N_CONFIGS}]")
    cfg = dict(CONFIGS[sweep_step - 1])
    cfg['sweep_step'] = sweep_step
    return cfg


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    arg = sys.argv[1]
    if arg == '--count':
        print(N_CONFIGS)
        return
    if arg == '--print':
        for i, cfg in enumerate(CONFIGS, 1):
            print(i, cfg)
        return

    sweep_step = int(arg)
    cfg = build_config(sweep_step)

    import exp_to_imp_transformer_full_context as m
    m.config = cfg
    print(cfg)
    print('---------.--------')
    m.main()


if __name__ == '__main__':
    main()
