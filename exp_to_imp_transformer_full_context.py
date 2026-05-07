import os, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import random
import matplotlib.pyplot as plt
import numpy as np
import itertools
from utils import *
from utils import is_mixture_curriculum, underlying_curriculum, mixture_stage_range
from model_utils import *
torch.set_printoptions(threshold=torch.inf)

import fire, math
os.environ["OMP_NUM_THREADS"] = "1"

# -------------------------------
# Hyperparameter definitions
# -------------------------------
class my_args:
    task = 'full_C2'
    depth = 2
    T = 15
    d_embd = 128
    n_heads = 2
    mpl_width = 4*128
    lr = 1e-3
    B = 32
    iters = 2500
    curr_type = 'none'
    step_size = 1
    curr_alpha = 0.1
    threshold = 0.01
    reset_optimizer = False
    reduce_lr = False
    model_type = 'gpt2'
    seed = 3
    reinit_MLP = False
    reinit_attn = False
    padded_input = True
    mix_eos_pad = False
    hint_length = False
    test_hint_value = 2
    # tied_embeddings = False

def get_args():
    args = my_args()

    args.task = config['task']
    args.depth = config['depth']
    args.T = config['T']
    args.d_embd = config['d_embd']
    args.n_heads = config['n_heads']
    args.mpl_width = config['mpl_width']
    args.lr = config['lr']
    args.B = config['B']
    args.iters = config['iters']
    args.curr_type = config['curr_type']
    args.step_size = config['step_size']
    args.curr_alpha = config['curr_alpha']
    args.threshold = config['threshold']
    args.reset_optimizer = config['reset_optimizer']
    args.reduce_lr = config['reduce_lr']
    args.model_type = config['model_type']
    args.seed = config['seed']
    args.reinit_MLP = config['reinit_MLP']
    args.reinit_attn = config['reinit_attn']
    args.padded_input = config['padded_input_no_pred_last_finetune']
    args.mix_eos_pad = config['mix_eos_pad']
    args.hint_length = config['hint_length']
    args.test_hint_value = config['test_hint_value']
    # args.tied_embeddings = config['tied_embeddings']

    return args

def main():
    # if config['curr_type'] == 'none' and config['threshold'] != 0.1:
    #     # if no curriculum, threshold should be 0.1
    #     return
    # run_before = ['full_C3', 'full_C5', 'full_C11', 'full_C12']
    # if config['task'] in run_before and config['mpl_width'] == None:
    #     # for C3, mpl_width=2048 has been run
    #     return
    STEP = 500
    path = f'./results_exp_to_imp_post_summer'
    path = os.path.join(path, config.get('run_tag', 'new_format_q0_Cn_uniform_dist'))
    for k, v in config.items():
        if ('sweep' in k):
            continue
        if k == 'run_tag':
            continue
        if isinstance(v, list):
            v = '_'.join(map(str, v)) # e.g. [0, 1] -> '0_1'
        if k == 'reset_optimizer' and v == False:
            continue
        if k == 'reinit_MLP' and v == False:
            continue
        if k == 'reinit_attn' and v == False:
            continue
        if 'padded_input' in k and v == False:
            continue
        if k == 'mix_eos_pad' and v == False:
            continue
        if k == 'hint_length' and v == False:
            continue
        if k == 'test_hint_value' and v == 2:
            continue
        if k == 'tied_embeddings' and v == True:
            continue
        path = os.path.join(path, f'{k}_{v}')
    os.makedirs(path, exist_ok=True)

    fig_path = os.path.join(path, 'figures')
    os.makedirs(fig_path, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using {device}')

    args = get_args()

    is_mix = is_mixture_curriculum(args.curr_type)

    # set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # draw removal order at random
    if config['curr_type'] == 'random_order':
        remove_order = [x.item() + 1 for x in torch.randperm(args.T-1)]
        print("Remove order:", remove_order)
    else:
        remove_order = None

    # define dataset
    # Track per-yield stage for mixture training so we can plot the visited-stage
    # histogram afterward; eval datasets keep track_stage=False.
    train_track_stage = is_mixture_curriculum(args.curr_type)
    if args.task == 'full_C2':
        # p_bias = 0.5 gives uniform distribution for n = 2
        dataset = FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=0.5, remove_order=remove_order, padded_input=args.padded_input, batch_size=args.B, mix_eos_pad=args.mix_eos_pad, hint_length=args.hint_length, track_stage=train_track_stage)
    elif args.task.startswith('full_C'):
        # p_bias = 0 gives uniform distribution for n > 2
        dataset = FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=0., remove_order=remove_order, padded_input=args.padded_input, batch_size=args.B, mix_eos_pad=args.mix_eos_pad, hint_length=args.hint_length, track_stage=train_track_stage)
    elif args.task.startswith('full_S'):
        dataset = FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=0., remove_order=remove_order, padded_input=args.padded_input, batch_size=args.B, mix_eos_pad=args.mix_eos_pad, hint_length=args.hint_length, track_stage=train_track_stage)
    dataloader = DataLoader(dataset, batch_size=args.B, num_workers=1, pin_memory=True)

    if args.task != 'graph_connectivity':
        # add ood evaluation datasets
        ood_loaders, ood_datasets = [], []

        p_s = [0.2, 0.4, 0.6, 0.8]
        for p in p_s:
            ood_datasets.append(FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=p, remove_order=remove_order, padded_input=args.padded_input, batch_size=args.B, mix_eos_pad=args.mix_eos_pad, hint_length=args.hint_length))
            ood_loaders.append(iter(DataLoader(ood_datasets[-1], batch_size=args.B, num_workers=1, pin_memory=True)))

    # define model
    base_model = get_model(args)
    if args.reinit_MLP:
        # might have to pass padded_input variable here
        model = StagewiseLMWrapper(base_model, target_pos=args.T) # position T+1 in 0-based indexing
    else:
        model = base_model
    model.to(device)

    # print whether the model uses tied embeddings
    if hasattr(model, 'transformer'):
        print(model.transformer.wte.weight is model.lm_head.weight)
    elif hasattr(model, 'gpt_neox'):
        print(model.gpt_neox.embed_in.weight is model.embed_out.weight)

    # print the total number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {num_params}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    if args.reduce_lr:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
    model.train()

    if args.task != 'graph_connectivity':
        # ood accuracy storage
        acc_ood = {p: [] for p in p_s}
        lengths_ood = {p: [] for p in p_s}

    # decide iters_per_stage if no threshold is given (skipped for mixture: no stage advancement)
    if args.threshold is None and args.curr_type != 'none' and not is_mix:
        # if no threshold, allocate a total budget for number of steps
        if args.task == 'graph_connectivity':
            budget = int(args.T + 2)
        elif args.curr_type == 'even':
            # log stages
            budget = int(math.log2(args.T))
        elif args.padded_input:
            # plus one for final stage
            budget = int(args.T + 1)
        else:
            budget = int(args.T)
        iters_per_stage = np.cumsum(geometric_soft(budget, args.iters, alpha=args.curr_alpha)).tolist()
        print(f"iters_per_stage: {iters_per_stage}")

    # save initial model
    # torch.save(model.state_dict(), os.path.join(path, f'init_model.pth'))

    # Per-stage eval loaders (mixture only): one loader per underlying-curriculum stage,
    # so we can track how the mixture-trained model performs at each individual stage.
    per_stage_loaders = {}
    per_stage_acc = {}
    if is_mix:
        mix_underlying = underlying_curriculum(args.curr_type)
        mix_lo, mix_hi = mixture_stage_range(args.curr_type, args.T, args.task)
        per_stage_p_bias = 0.5 if args.task == 'full_C2' else 0.
        for s in range(mix_lo, mix_hi + 1):
            ds_s = FullContextDataset(
                T=args.T, stage=s, curriculum_type=mix_underlying, _type=args.task,
                p_bias=per_stage_p_bias, remove_order=remove_order, padded_input=args.padded_input,
                hint_length=args.hint_length,
            )
            # num_workers=0: per-stage eval only runs every STEP iters, and there are
            # T such loaders. Spawning T worker processes would oversubscribe a 2-CPU
            # allocation; synchronous generation is fast enough for the small batches.
            per_stage_loaders[s] = iter(DataLoader(ds_s, batch_size=args.B, num_workers=0, pin_memory=True))
            per_stage_acc[s] = []
        print(f"Mixture mode: per-stage eval set up for stages {mix_lo}..{mix_hi} "
              f"(underlying='{mix_underlying}')")

    stage, success = 1, False
    times_of_stage = {}
    loader = iter(dataloader)
    temp = [0., 1.]
    train_loss, acc, lengths = [], {}, {}
    eval_task_type = 'graph_connectivity' if args.task == 'graph_connectivity' else 'automaton'
    # set keys of acc and lengths to be the same as temp
    for t in temp:
        acc[t] = []
        lengths[t] = []
    # Hint-extras eval: at every snapshot, also probe at multiple length-hint
    # values (shortest=2, T/4, T/2, longest=T+1) to track how accuracy and
    # emitted-length correctness vary with the hint.
    if args.hint_length:
        eval_hints = sorted({2, max(2, (args.T + 1) // 4), max(2, (args.T + 1) // 2), args.T + 1})
        short_hint, long_hint = eval_hints[0], eval_hints[-1]
        print(f'eval hint values: {eval_hints}')
        acc_by_hint = {L: {t: [] for t in temp} for L in eval_hints}
        len_correct_by_hint = {L: {t: [] for t in temp} for L in eval_hints}
        if args.task != 'graph_connectivity':
            ood_acc_by_hint = {L: {p: [] for p in p_s} for L in (short_hint, long_hint)}
            ood_len_correct_by_hint = {L: {p: [] for p in p_s} for L in (short_hint, long_hint)}
    # Per-stage visit counter (mixture only). Indexed by underlying-curriculum
    # stage; one increment per training sample.
    stage_visits = {}
    if is_mix:
        for s in range(mix_lo, mix_hi + 1):
            stage_visits[s] = 0
    for step in range(args.iters+1):
        batch = next(loader)
        if train_track_stage:
            inputs, targets, stages_b = batch
            for s in stages_b.tolist():
                stage_visits[s] = stage_visits.get(s, 0) + 1
        else:
            inputs, targets = batch
        inputs = inputs.to(device)
        targets = targets.to(device)
        if step < 1:
            print(inputs[:3], targets[:3])
        optimizer.zero_grad()

        model.train()
        outputs = model(input_ids=inputs)
        logits = outputs.logits # logits shape should be [batch_size, seq_len, vocab_size]

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        loss.backward()
        # learning rate scheduler step
        if args.reduce_lr:
            # store current LR before scheduler step
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            
            scheduler.step(loss)
            
            # check if any learning rate changed
            new_lrs = [group['lr'] for group in optimizer.param_groups]

            if current_lrs != new_lrs:
                print(f"Learning rate was reduced")
        optimizer.step()


        if args.curr_type == 'none' or is_mix:
            # No stage advancement: 'none' has nothing to advance; mixture mode samples
            # the stage uniformly per yield inside the dataset.
            pass
        elif args.threshold is None:
            # change stage based on the number of iters_per_stage
            if step % iters_per_stage[stage-1] == 0 and step > 0 and stage < budget:
                # save model at the end of each stage
                # torch.save(model.state_dict(), os.path.join(path, f'model_stage_{stage}.pth'))

                times_of_stage[stage] = step
                stage += 1
                print(f"------Stage {stage}: Loss = {loss.item():.4f}-------")

                dataset.set_stage(stage)
                # respawn the dataloader
                dataloader = DataLoader(dataset,
                                        batch_size=args.B,
                                        num_workers=1,
                                        pin_memory=True)
                loader = iter(dataloader)
                # print a sample from the new dataset
                _inputs, _targets = next(loader)
                print("a sample from the new dataset:", _inputs[0], _targets[0])

                if args.task != 'graph_connectivity':
                    # update the stage for the ood datasets
                    for j, ood_dataset in enumerate(ood_datasets):
                        ood_dataset.set_stage(stage)

                        # respawn the ood dataloaders
                        ood_loaders[j] = iter(DataLoader(ood_dataset, batch_size=args.B, num_workers=1, pin_memory=True))
                
                if args.reinit_MLP:
                    if args.curr_type != 'left':
                        print('MLP initialization experiment is not implemented for this curriculum type.')
                    else:
                        model.reinit_stage_mlp()
                        print(f"Reinitialized position T+1 MLP for stage {stage}")
                        print(model.pos_mlp, model.pos_mlp.fc2.weight.shape)
                if args.reinit_attn:
                    print(f"Reinitializing attention blocks for stage {stage}")
                    reinit_attention_blocks(model)

                if args.reset_optimizer:
                    # reset the optimizer
                    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
                    print("Optimizer reset")
                    if args.reduce_lr:
                        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
                        print("Scheduler reset")

        elif loss < args.threshold:
            # save model at the end of each stage
            # torch.save(model.state_dict(), os.path.join(path, f'model_stage_{stage}.pth'))\

            times_of_stage[stage] = step
            stage += 1
            print(f"------Stage {stage}: Loss = {loss.item():.4f}-------")
            if stage > args.T and args.curr_type != 'even':
                success = True
                break
            elif stage > (math.log2(args.T) + 1) and args.curr_type == 'even':
                success = True
                break
            dataset.set_stage(stage)
            # respawn the dataloader
            dataloader = DataLoader(dataset,
                                    batch_size=args.B,
                                    num_workers=1,
                                    pin_memory=True)
            loader = iter(dataloader)
            # print a sample from the new dataset
            inputs, targets = next(loader)
            print("a sample from the new dataset:", inputs[0], targets[0])

            # update the stage for the ood datasets
            for j, ood_dataset in enumerate(ood_datasets):
                ood_dataset.set_stage(stage)

                # respawn the ood dataloaders
                ood_loaders[j] = iter(DataLoader(ood_dataset, batch_size=args.B, num_workers=1, pin_memory=True))
            if args.reset_optimizer:
                # reset the optimizer
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
                print("Optimizer reset")
                if args.reduce_lr:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
                    print("Scheduler reset")                    

        if step % STEP == 0:
            print(f"Step {step}: Loss = {loss.item():.4f}")
            for t in temp:
                if t == 0.:
                    _acc, _lengths = evaluate_model(model, loader, args.T, verbose=False, return_len=True, temperature=1.0, do_sample=False, task_type=eval_task_type, padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=args.hint_length, force_hint=args.test_hint_value if args.hint_length else None) # temperature 1.0 is important here
                else:
                    _acc, _lengths = evaluate_model(model, loader, args.T, verbose=False, return_len=True, temperature=t, do_sample=True, task_type=eval_task_type, padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=args.hint_length, force_hint=args.test_hint_value if args.hint_length else None)
                print(f"Autoregressive Accuracy at temperature {t}: {_acc.item():.4f}")
                acc[t].append(_acc.item())
                lengths[t].append(_lengths.cpu().numpy())
            train_loss.append(loss.item())

            if is_mix:
                # Per-stage eval: prompt the mixture-trained model with each underlying
                # curriculum stage to see how performance varies across stages. With a
                # length hint, force_hint=None so the per-stage dataset's natural hint
                # (matching the training distribution at this stage) is used; this
                # measures on-distribution accuracy per stage, not the internalization
                # probe.
                for s in range(mix_lo, mix_hi + 1):
                    _acc, _ = evaluate_model(
                        model, per_stage_loaders[s], args.T,
                        verbose=False, return_len=True,
                        temperature=1.0, do_sample=False,
                        task_type=eval_task_type, padded_input=args.padded_input,
                        stage=s, curr=mix_underlying,
                        hint_length=args.hint_length, force_hint=None,
                    )
                    per_stage_acc[s].append(_acc.item())
                    print(f"Per-stage acc (stage={s}): {_acc.item():.4f}")

            if args.task != 'graph_connectivity':
                # ood evaluation
                for i, p in enumerate(p_s):
                    _acc, _lengths = evaluate_model(model, ood_loaders[i], args.T, verbose=False, return_len=True, temperature=1.0, do_sample=False, task_type='automaton', padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=args.hint_length, force_hint=args.test_hint_value if args.hint_length else None)
                    print(f"OOD Autoregressive Accuracy for p={p}: {_acc.item():.4f}")
                    acc_ood[p].append(_acc.item())
                    lengths_ood[p].append(_lengths.cpu().numpy())

            if args.hint_length:
                for L in eval_hints:
                    for t in temp:
                        if t == 0.:
                            _acc, _lengths = evaluate_model(model, loader, args.T, verbose=False, return_len=True, temperature=1.0, do_sample=False, task_type=eval_task_type, padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=True, force_hint=L)
                        else:
                            _acc, _lengths = evaluate_model(model, loader, args.T, verbose=False, return_len=True, temperature=t, do_sample=True, task_type=eval_task_type, padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=True, force_hint=L)
                        acc_by_hint[L][t].append(_acc.item())
                        len_correct_by_hint[L][t].append(((_lengths == L - 1).float().mean()).item())
                if args.task != 'graph_connectivity':
                    for L in (short_hint, long_hint):
                        for i, p in enumerate(p_s):
                            _acc, _lengths = evaluate_model(model, ood_loaders[i], args.T, verbose=False, return_len=True, temperature=1.0, do_sample=False, task_type='automaton', padded_input=args.padded_input, stage=stage, curr=args.curr_type, hint_length=True, force_hint=L)
                            ood_acc_by_hint[L][p].append(_acc.item())
                            ood_len_correct_by_hint[L][p].append(((_lengths == L - 1).float().mean()).item())

    # # save final model
    # torch.save(model.state_dict(), os.path.join(path, f'final_model.pth'))

    # End-of-training forced eval: deployment-time CoT-internalization probe.
    # Single forward pass on the natural inference prompt, greedy argmax at the
    # answer slot. No scratch tokens, no padding -- the point is to measure the
    # accuracy attainable when inference is collapsed to one token.
    print('Running end-of-training forced (single-token) eval...')
    acc_forced_iid = evaluate_model_forced(model, loader, args.T, task_type=eval_task_type, hint_length=args.hint_length, padded_input=args.padded_input, force_hint=args.test_hint_value).item()
    print(f"Forced-inference accuracy (IID): {acc_forced_iid:.4f}")
    if args.task != 'graph_connectivity':
        acc_forced_ood = []
        for i, p in enumerate(p_s):
            a = evaluate_model_forced(model, ood_loaders[i], args.T, task_type='automaton', hint_length=args.hint_length, padded_input=args.padded_input, force_hint=args.test_hint_value).item()
            print(f"Forced-inference accuracy (OOD p={p}): {a:.4f}")
            acc_forced_ood.append(a)

    # save the curves
    print('Saving curves and stats...')
    np.save(os.path.join(path, 'train_loss.npy'), np.array(train_loss))
    np.save(os.path.join(path, 'acc.npy'), {k: np.array(v) for k, v in acc.items()})
    np.save(os.path.join(path, 'lengths.npy'), {k: np.array(v) for k, v in lengths.items()})
    np.save(os.path.join(path, 'acc_forced.npy'), np.array(acc_forced_iid))

    if args.task != 'graph_connectivity':
        # save the ood accuracies
        np.save(os.path.join(path, 'ood_acc.npy'), np.array(list(acc_ood.values())))
        np.save(os.path.join(path, 'ood_acc_forced.npy'), np.array(acc_forced_ood))

    if args.hint_length:
        np.save(os.path.join(path, 'acc_by_hint.npy'),
                {L: {t: np.array(v) for t, v in d.items()} for L, d in acc_by_hint.items()})
        np.save(os.path.join(path, 'len_correct_by_hint.npy'),
                {L: {t: np.array(v) for t, v in d.items()} for L, d in len_correct_by_hint.items()})
        if args.task != 'graph_connectivity':
            np.save(os.path.join(path, 'ood_acc_by_hint.npy'),
                    {L: {p: np.array(v) for p, v in d.items()} for L, d in ood_acc_by_hint.items()})
            np.save(os.path.join(path, 'ood_len_correct_by_hint.npy'),
                    {L: {p: np.array(v) for p, v in d.items()} for L, d in ood_len_correct_by_hint.items()})

    if is_mix:
        np.save(os.path.join(path, 'per_stage_acc.npy'),
                {s: np.array(v) for s, v in per_stage_acc.items()})
        np.save(os.path.join(path, 'stage_visits.npy'),
                {s: int(v) for s, v in stage_visits.items()})

        stages_sorted = sorted(stage_visits.keys())
        counts = [stage_visits[s] for s in stages_sorted]
        plt.figure()
        plt.bar([str(s) for s in stages_sorted], counts)
        plt.xlabel('mixture stage')
        plt.ylabel('# training samples')
        plt.title(f'stage-visit histogram ({args.curr_type}, T={args.T})')
        plt.savefig(os.path.join(fig_path, 'stage_visits.pdf'), bbox_inches='tight', dpi=300)
        plt.close()

    # save whether we succeeded
    np.save(os.path.join(path, 'curriculum_stats.npy'), np.array([success, stage]))

    # save the times of each stage
    np.save(os.path.join(path, 'times_of_stage.npy'), np.array(list(times_of_stage.values())))
    
    plt.plot(range(0, len(train_loss) * STEP, STEP), train_loss)
    # draw vertical lines for the onset of each stage and write with text the stage number
    for stage, step in times_of_stage.items():
        plt.axvline(x=step, color='b', linestyle='--')
        plt.text(step, 0.1, f'Stage {stage}', rotation=90, verticalalignment='bottom', horizontalalignment='right')
    plt.xlabel('iters')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(os.path.join(fig_path, 'train_loss.pdf'), bbox_inches='tight', dpi=300)
    plt.close()

    plt.plot(range(0, len(acc[0.0]) * STEP, STEP), acc[0.0], label='Temp=0.0')
    plt.plot(range(0, len(acc[1.0]) * STEP, STEP), acc[1.0], label='Temp=1.0')
    plt.xlabel('iters')
    plt.ylabel('Accuracy (%)')
    plt.title('Test Accuracy')
    plt.legend()
    plt.savefig(os.path.join(fig_path, 'acc.pdf'), bbox_inches='tight', dpi=300)
    plt.close()

def retrieve_config(sweep_step):
    grid = {
        'task': ['full_S3'], # f'full_C{i}' for i in range(2, 11) range(3, 20) C3 to C19
        'T': [15, 20, 25],
        'depth': [4],
        'd_embd': [512],
        'n_heads': [128],
        'mpl_width': [None],
        'lr': [3e-4],
        'B': [128],
        'iters': [200000],
        'curr_type': ['none'],
        'step_size': [1],
        'curr_alpha': [0.],
        'threshold': [None],
        'reset_optimizer': [True],
        'reduce_lr': [False],
        'model_type': ['gpt2'], # gpt2, gpt_neox
        'seed': list(range(36, 66)), # list(range(36, 42)) + list(range(45, 66)),
        'reinit_MLP': [False],
        'reinit_attn': [False],
        'padded_input_no_pred_last_finetune': [False],
        'mix_eos_pad': [False],
        'hint_length': [False],
        'test_hint_value': [2]
        # 'tied_embeddings': [False]
    }
    
    grid_setups = list(
        dict(zip(grid.keys(), values)) for values in itertools.product(*grid.values())
    )
    step_grid = grid_setups[sweep_step - 1]  # slurm var will start from 1
    
    config = {
        'sweep_step': sweep_step,
        'task': step_grid['task'],
        'T': step_grid['T'],
        'depth': step_grid['depth'],
        'd_embd': step_grid['d_embd'],
        'n_heads': step_grid['n_heads'],
        'mpl_width': step_grid['mpl_width'],
        'lr': step_grid['lr'],
        'B': step_grid['B'],
        'iters': step_grid['iters'],
        'curr_type': step_grid['curr_type'],
        'step_size': step_grid['step_size'],
        'curr_alpha': step_grid['curr_alpha'],
        'threshold': step_grid['threshold'],
        'reset_optimizer': step_grid['reset_optimizer'],
        'reduce_lr': step_grid['reduce_lr'],
        'model_type': step_grid['model_type'],
        'seed': step_grid['seed'],
        'reinit_MLP': step_grid['reinit_MLP'],
        'reinit_attn': step_grid['reinit_attn'],
        'padded_input_no_pred_last_finetune': step_grid['padded_input_no_pred_last_finetune'],
        'mix_eos_pad': step_grid['mix_eos_pad'],
        'hint_length': step_grid['hint_length'],
        'test_hint_value': step_grid['test_hint_value']
        # 'tied_embeddings': step_grid['tied_embeddings']
    }
    
    return config

def pre_main(sweep_step):
    global config
    config = retrieve_config(sweep_step)
    print(config)
    print('---------.--------')
    main()

if __name__ == '__main__':
    fire.Fire(pre_main)