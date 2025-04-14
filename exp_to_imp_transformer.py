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

import fire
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
    args.seed = config['seed']

    return args

def main():
    STEP = 1000
    path = f'./results_exp_to_imp'
    for k, v in config.items():
        if ('sweep' in k):
            continue
        if isinstance(v, list):
            v = '_'.join(map(str, v)) # e.g. [0, 1] -> '0_1'
        path = os.path.join(path, f'{k}_{v}')
    os.makedirs(path, exist_ok=True)

    fig_path = os.path.join(path, 'figures')
    os.makedirs(fig_path, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using {device}')

    args = get_args()
    # set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    dataset = FreshSlidingWindowDataset(n=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task)

    dataloader = DataLoader(dataset, batch_size=args.B)

    # if mlp_width is None, set it to d_embd * 4
    if args.mpl_width is None:
        args.mpl_width = args.d_embd * 4
    if args.task.startswith('full_C'):
        states_n = int(args.task[6:])
        gpt_config = GPT2Config(
            vocab_size=2*states_n,    # Tokens: 0 and 1
            n_positions=args.T,   # Transformer sees sequences of length T
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    elif args.type == 'full_parity':
        gpt_config = GPT2Config(
            vocab_size=4,    # Tokens: 0 and 1
            n_positions=args.T,   # Transformer sees sequences of length T
            n_embd=args.d_embd,   # Embedding dimension
            n_layer=args.depth,   # Number of transformer blocks
            n_head=args.n_heads,   # Number of attention heads
            n_inner=args.mpl_width,  # Feedforward layer size
            activation_function="gelu_new",
            seed=args.seed
        )
    model = GPT2LMHeadModel(gpt_config)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()

    train_loss, train_acc = [], []
    stage, success = 1, False
    for step in range(args.epochs):
        inputs, targets = next(iter(dataloader))
        inputs = inputs.to(device)
        targets = targets.to(device)
        if step == 0:
            print(inputs, targets)
        optimizer.zero_grad()

        outputs = model(input_ids=inputs)
        logits = outputs.logits # logits shape should be [batch_size, seq_len, vocab_size]

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        loss.backward()
        optimizer.step()

        if loss < args.threshold and args.curr_type != 'none':
            stage += 1
            print(f"------Stage {stage}: Loss = {loss.item():.4f}-------")
            if stage > args.T:
                success = True
                break
            dataset.set_stage(stage)

        if step % STEP == 0:
            print(f"Step {step}: Loss = {loss.item():.4f}")
            # compute accuracy at the last token
            mask = (targets != -1)
            
            acc = (logits.argmax(-1) == targets) * mask
            acc = acc.sum() / mask.sum()
            print(f"Accuracy: {acc.item():.4f}")
            train_acc.append(acc.item())
            train_loss.append(loss.item())

    plt.plot(range(0, len(train_loss) * STEP, STEP), train_loss)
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

    # save the curves
    np.save(os.path.join(path, 'train_loss.npy'), np.array(train_loss))
    np.save(os.path.join(path, 'train_acc.npy'), np.array(train_acc))

    # save the model
    torch.save(model.state_dict(), os.path.join(path, 'model.pth'))

    # save whether we succeeded
    np.save(os.path.join(path, 'curriculum_stats.npy'), np.array([success, stage]))
    

def retrieve_config(sweep_step):
    grid = {
        'task': ['full_C4', 'full_C15'],
        'depth': [2, 4, 8, 16],
        'T': [5, 10, 25],
        'd_embd': [128],
        'n_heads': [2],
        'mpl_width': [None],
        'lr': [1e-4],
        'B': [256],
        'epochs': [100000],
        'curr_type': ['right', 'left', 'none'],
        'step_size': [1],
        'threshold': [0.01],
        'seed': [42, 43, 44, 45, 46]
    }
    
    grid_setups = list(
        dict(zip(grid.keys(), values)) for values in itertools.product(*grid.values())
    )
    step_grid = grid_setups[sweep_step - 1]  # slurm var will start from 1
    
    config = {
        'sweep_step': sweep_step,
        'task': step_grid['task'],
        'depth': step_grid['depth'],
        'T': step_grid['T'],
        'd_embd': step_grid['d_embd'],
        'n_heads': step_grid['n_heads'],
        'mpl_width': step_grid['mpl_width'],
        'lr': step_grid['lr'],
        'B': step_grid['B'],
        'epochs': step_grid['epochs'],
        'curr_type': step_grid['curr_type'],
        'step_size': step_grid['step_size'],
        'threshold': step_grid['threshold'],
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
