import os, argparse
import pickle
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

from transformers import GPT2Config, GPT2LMHeadModel

import fire, math
os.environ["OMP_NUM_THREADS"] = "1"

# -------------------------------
# Hyperparameter definitions
# -------------------------------
class my_args:
    task = 'full_parity'
    depth = 2
    T = 15
    d_embd = 128
    n_heads = 2
    mpl_width = 4*128
    lr = 1e-3
    B = 32
    epochs = 2500
    curr_type = 'none'
    step_size = 1
    threshold = 0.01
    reset_optimizer = False
    reduce_lr = False
    seed = 3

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
    args.epochs = config['epochs']
    args.curr_type = config['curr_type']
    args.step_size = config['step_size']
    args.threshold = config['threshold']
    args.reset_optimizer = config['reset_optimizer']
    args.reduce_lr = config['reduce_lr']
    args.seed = config['seed']

    return args


def main():
    if config['curr_type'] == 'none' and config['threshold'] != 0.1:
        # if no curriculum, threshold should be 0.1
        return
    STEP = 1000
    path = f'./results_exp_to_imp_full_context'
    for k, v in config.items():
        if ('sweep' in k):
            continue
        if isinstance(v, list):
            v = '_'.join(map(str, v)) # e.g. [0, 1] -> '0_1'
        if k == 'reset_optimizer' and v == False:
            continue
        path = os.path.join(path, f'{k}_{v}')
    os.makedirs(path, exist_ok=True)

    fig_path = os.path.join(path, 'figures')
    os.makedirs(fig_path, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using {device}')

    args = get_args()
    
    # choose removal order before random seed
    if config['curr_type'] == 'random_order':
        remove_order = [x.item() for x in torch.randperm(args.T-1)]
        print("Remove order:", remove_order)
    else:
        remove_order = None


    # set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    if args.task.startswith('full_C') or args.task.startswith('full_S'):
        dataset = FullContextDataset(n=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, remove_order=remove_order)
    elif args.task.startswith('grid_world'):
        # binary inputs
        dataset = FullContextDataset(n=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=0.5, remove_order=remove_order)

    # add ood evaluation datasets for circular automata
    ood_datasets = []
    if args.task.startswith('full_C') or args.task.startswith('full_S'):
        p_s = [0.2, 0.4, 0.6, 0.8, 1.]
        for p in p_s:
            ood_datasets.append(FullContextDataset(n=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=p, remove_order=remove_order))
    if args.task.startswith('grid_world'):
        p_s = [0.4, 0.3, 0.2, 0.1, 0.]
        for p in p_s:
            ood_datasets.append(FullContextDataset(n=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=p, remove_order=remove_order))
    
    dataloader = DataLoader(dataset, batch_size=args.B, num_workers=1, pin_memory=True)

    # if mlp_width is None, set it to d_embd * 4
    if args.mpl_width is None:
        args.mpl_width = args.d_embd * 4
    if args.task.startswith('full_C'):
        states_n = int(args.task[6:])
        if args.curr_type == 'none':
            # if no curriculum, context length equal to T
            context_len = args.T
        else:
            # if curriculum, context length equal to 2*T-1
            context_len = 2 * args.T - 1
        gpt_config = GPT2Config(
            vocab_size=2*states_n,    
            n_positions=context_len,   # Transformer sees sequences of length T or 2*T-1
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    elif args.task == 'full_parity':
        gpt_config = GPT2Config(
            vocab_size=4,    # Tokens: 0 and 1
            n_positions=2*args.T-1,   # Transformer sees sequences of length 2*T-1
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    elif args.task.startswith('grid_world'):
        states_n = int(args.task[10:])
        gpt_config = GPT2Config(
            vocab_size=states_n+2,   
            n_positions=2*args.T-1,   # Transformer sees sequences of length 2*T-1
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    elif args.task.startswith('full_S'):
        perm_n = int(args.task[6:])
        # number of states equal to perm_n factorial
        states_n = np.math.factorial(perm_n)
        if args.curr_type == 'none':
            # if no curriculum, context length equal to T
            context_len = args.T
        else:
            # if curriculum, context length equal to 2*T-1
            context_len = 2 * args.T - 1
        gpt_config = GPT2Config(
            vocab_size=states_n+4,   # 4 permutation actions: 0, 1, 2, 3
            n_positions=context_len,   # Transformer sees sequences of length 2*T-1
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    model = GPT2LMHeadModel(gpt_config)
    model.to(device)

    # print the total number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {num_params}')

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.reduce_lr:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
    model.train()

    train_loss, train_acc = [], []
    if args.task.startswith('full_C') or args.task.startswith('full_S'):
        acc_ood = {p: [] for p in [0.2, 0.4, 0.6, 0.8, 1.]}
    elif args.task.startswith('grid_world'):
        acc_ood = {p: [] for p in [0.4, 0.3, 0.2, 0.1, 0.]}
    stage, success = 1, False
    times_of_stage = {}
    loader = iter(dataloader)
    for step in range(args.epochs):
        inputs, targets = next(loader)
        inputs = inputs.to(device)
        targets = targets.to(device)
        if step < 2:
            print(inputs, targets)
        optimizer.zero_grad()

        outputs = model(input_ids=inputs)
        logits = outputs.logits # logits shape should be [batch_size, seq_len, vocab_size]

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        loss.backward()
        if args.reduce_lr:
            # store current LR before scheduler step
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            
            scheduler.step(loss)
            
            # check if any learning rate changed
            new_lrs = [group['lr'] for group in optimizer.param_groups]

            if current_lrs != new_lrs:
                print(f"Learning rate was reduced")
        optimizer.step()

        if loss < args.threshold and args.curr_type != 'none':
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
                # sanity check
                # print(f"ood_dataset {j} stage: {ood_dataset.stage}")
            if args.reset_optimizer:
                # reset the optimizer
                optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
                print("Optimizer reset")
                if args.reduce_lr:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
                    print("Scheduler reset")                    

        if step % STEP == 0:
            print(f"Step {step}: Loss = {loss.item():.4f}")
            # compute accuracy at the last token
            mask = (targets != -1)
            
            acc = (logits.argmax(-1) == targets) * mask
            acc = acc.sum() / mask.sum()
            print(f"Accuracy: {acc.item():.4f}")
            train_acc.append(acc.item())
            train_loss.append(loss.item())

            # ood evaluation
            for j, ood_dataset in enumerate(ood_datasets):
                assert ood_dataset.stage == stage
                ood_dataloader = DataLoader(ood_dataset, batch_size=100)
                accs = []
                for i, (ood_inputs, ood_targets) in enumerate(ood_dataloader):
                    with torch.no_grad():
                        ood_inputs = ood_inputs.to(device)
                        ood_targets = ood_targets.to(device)
                        outputs = model(input_ids=ood_inputs)
                        logits = outputs.logits
                        mask = (ood_targets != -1)
                        acc = (logits.argmax(-1) == ood_targets) * mask
                        acc = acc.sum() / mask.sum()
                        accs.append(acc.item())
                    if i > 10:
                        break
                acc_ood[p_s[j]].append(np.mean(accs))
                print(f"OOD Accuracy for p={p_s[j]}: {np.mean(accs):.4f}")


    # save the curves
    np.save(os.path.join(path, 'train_loss.npy'), np.array(train_loss))
    np.save(os.path.join(path, 'train_acc.npy'), np.array(train_acc))

    # save the ood accuracies
    np.save(os.path.join(path, 'ood_acc.npy'), np.array(list(acc_ood.values())))

    # save the model
    torch.save(model.state_dict(), os.path.join(path, 'model.pth'))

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

    plt.plot(range(0, len(train_acc) * STEP, STEP), train_acc)
    plt.xlabel('iters')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.savefig(os.path.join(fig_path, 'train_acc.pdf'), bbox_inches='tight', dpi=300)
    plt.close()

def retrieve_config(sweep_step):
    grid = {
        'task': ['full_C2', 'full_C5'],
        'T': [15],
        'depth': [16, 20],
        'd_embd': [16],
        'n_heads': [8],
        'mpl_width': [16],
        'lr': [1e-3],
        'B': [256],
        'epochs': [100000],
        'curr_type': ['left', 'right', 'random_order', 'linear_composition'],
        'step_size': [1],
        'threshold': [0.01, 0.1],
        'reset_optimizer': [True],
        'reduce_lr': [False],
        'seed': [42, 43, 44]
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
        'epochs': step_grid['epochs'],
        'curr_type': step_grid['curr_type'],
        'step_size': step_grid['step_size'],
        'threshold': step_grid['threshold'],
        'reset_optimizer': step_grid['reset_optimizer'],
        'reduce_lr': step_grid['reduce_lr'],
        'seed': step_grid['seed']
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