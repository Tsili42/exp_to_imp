"""Driver for the C2 mixture sweep with EOS-padding (option ii flavor B).

Each training sample independently draws a stage from {1..T}; the resulting
variable-length sequence is right-padded with EOS tokens to length 2T+1, and
the loss is masked (-1) past the true sequence end. Compared to the
batch-uniform unpadded sweep (launch_c2_mixture_unpadded.py), stage now
varies per sample within a batch, but the model still gets no length hint:
no sentinel tokens reveal the stage and no positional crutch fixes the
answer slot.

Non-mixture comparisons (none/left/right/linear_composition with
padded_input=False) already exist from launch_c2_mixture_unpadded.py and
are the appropriate baselines for both this sweep and the batch-uniform
sweep, so they are not duplicated here.

Grid: 3 T x 3 mix curr_types x 5 seeds = 45 configs.

Usage:
    python launch_c2_mixture_eos_pad.py <sweep_step>
    python launch_c2_mixture_eos_pad.py --print
    python launch_c2_mixture_eos_pad.py --count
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
    'iters':      [50000],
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
    'hint_length': [False],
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
