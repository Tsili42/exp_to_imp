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
from model_utils import *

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

    return args

def main():
    # if config['curr_type'] == 'none' and config['threshold'] != 0.1:
    #     # if no curriculum, threshold should be 0.1
    #     return
    STEP = 500
    path = f'./results_exp_to_imp_post_summer'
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

    # set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    
    # draw removal order at random
    if config['curr_type'] == 'random_order':
        remove_order = [x.item() for x in torch.randperm(args.T-1)]
        print("Remove order:", remove_order)
    else:
        remove_order = None

    # define dataset
    dataset = FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=0.5, remove_order=remove_order)

    # add ood evaluation datasets
    ood_loaders, ood_datasets = [], []
    
    p_s = [0., 0.2, 0.4, 0.6, 0.8, 1.0]
    for p in p_s:
        ood_datasets.append(FullContextDataset(T=args.T, stage=1, curriculum_type=args.curr_type, _type=args.task, p_bias=p, remove_order=remove_order))
        ood_loaders.append(iter(DataLoader(ood_datasets[-1], batch_size=args.B, num_workers=1, pin_memory=True)))

    dataloader = DataLoader(dataset, batch_size=args.B, num_workers=1, pin_memory=True)

    # define model
    model = get_model(args)
    model.to(device)

    # print the total number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f'Total number of parameters: {num_params}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    if args.reduce_lr:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1000)
    model.train()

    # ood accuracy storage
    acc_ood = {p: [] for p in p_s}
    lengths_ood = {p: [] for p in p_s}

    # decide iters_per_stage if no threshold is given
    if args.threshold is None and args.curr_type != 'none':
        # if no threshold, allocate a total budget for number of steps
        if args.curr_type == 'even':
            # log stages
            budget = int(math.log2(args.T))
        else:
            budget = int(args.T)
        iters_per_stage = np.cumsum(geometric_soft(budget, args.iters, alpha=args.curr_alpha)).tolist()
        print(f"iters_per_stage: {iters_per_stage}")
    
    stage, success = 1, False
    times_of_stage = {}
    loader = iter(dataloader)
    temp = [0., 1.]
    train_loss, acc, lengths = [], {}, {}
    # set keys of acc and lengths to be the same as temp
    for t in temp:
        acc[t] = []
        lengths[t] = []
    for step in range(args.iters+1):
        inputs, targets = next(loader)
        inputs = inputs.to(device)
        targets = targets.to(device)
        if step < 1:
            print(inputs, targets)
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


        if args.curr_type == 'none':
            # if no curriculum, just train the model
            pass
        elif args.threshold is None:
            # change stage based on the number of iters_per_stage
            if step % iters_per_stage[stage-1] == 0 and step > 0:
                # save model at the end of each stage
                torch.save(model.state_dict(), os.path.join(path, f'model_stage_{stage}.pth'))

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

        elif loss < args.threshold:
            # save model at the end of each stage
            torch.save(model.state_dict(), os.path.join(path, f'model_stage_{stage}.pth'))\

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
                    _acc, _lengths = evaluate_model(model, loader, args.T, verbose=True, return_len=True, temperature=1.0, do_sample=False) # temperature 1.0 is important here
                else:
                    _acc, _lengths = evaluate_model(model, loader, args.T, verbose=True, return_len=True, temperature=t, do_sample=True)
                print(f"Autoregressive Accuracy at temperature {t}: {_acc.item():.4f}")
                acc[t].append(_acc.item())
                lengths[t].append(_lengths.cpu().numpy())
            train_loss.append(loss.item())

            # ood evaluation
            for i, p in enumerate(p_s):
                _acc, _lengths = evaluate_model(model, ood_loaders[i], args.T, verbose=False, return_len=True, temperature=1.0, do_sample=False)
                print(f"OOD Autoregressive Accuracy for p={p}: {_acc.item():.4f}")
                acc_ood[p].append(_acc.item())
                lengths_ood[p].append(_lengths.cpu().numpy())


    # save the curves
    np.save(os.path.join(path, 'train_loss.npy'), np.array(train_loss))
    np.save(os.path.join(path, 'acc.npy'), {k: np.array(v) for k, v in acc.items()})
    np.save(os.path.join(path, 'lengths.npy'), {k: np.array(v) for k, v in lengths.items()})

    # save the ood accuracies
    np.save(os.path.join(path, 'ood_acc.npy'), np.array(list(acc_ood.values())))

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
        'task': ['full_S4', 'full_S6'],
        'T': [25],
        'depth': [30],
        'd_embd': [128, 512],
        'n_heads': [32],
        'mpl_width': [None],
        'lr': [3e-4],
        'B': [128],
        'iters': [50000],
        'curr_type': ['right', 'left', 'linear_composition'],
        'step_size': [1],
        'curr_alpha': [0.],
        'threshold': [None],
        'reset_optimizer': [True],
        'reduce_lr': [False],
        'model_type': ['gpt2', 'gpt_neox'], # gpt2, gpt_neox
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
        'iters': step_grid['iters'],
        'curr_type': step_grid['curr_type'],
        'step_size': step_grid['step_size'],
        'curr_alpha': step_grid['curr_alpha'],
        'threshold': step_grid['threshold'],
        'reset_optimizer': step_grid['reset_optimizer'],
        'reduce_lr': step_grid['reduce_lr'],
        'model_type': step_grid['model_type'],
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