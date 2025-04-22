# mlp_layer_by_layer_cot.py
import os
import math
import random
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import numpy as np
import matplotlib.pyplot as plt


class TeacherNetwork:
    """
    Reference network computing pairwise products over {0,1}^d
    r[0]=x,  r[l]_{j} = r[l-1]_{2j} * r[l-1]_{2j+1},  for l=1..L=log2(d)
    """
    def __init__(self, d: int):
        assert (d & (d-1)) == 0, "d must be a power of 2"
        self.d = d
        self.L = int(math.log2(d))

    def forward(self, x: torch.Tensor):
        r = [None] * (self.L + 1)
        r[0] = x
        for l in range(1, self.L + 1):
            prev = r[l-1]
            r[l] = prev[:, 0::2] * prev[:, 1::2]
        return r


def compute_teacher_projections(model, teacher, device, n_samples=2000):
    """
    Compute correlations between student outputs and teacher neuron activations.
    Returns an array of length = total teacher neurons.
    """
    model.eval()
    # sample random inputs
    X = torch.randint(0,2,(n_samples, teacher.d), dtype=torch.float32, device=device)
    # student outputs
    with torch.no_grad():
        student_out = model(X)  # (n_samples, tot_neurons)
        # teacher activations
        r_list = teacher.forward(X)
        teacher_flat = torch.cat(r_list, dim=1)  # (n_samples, tot_neurons)
        # per-neuron projection
        proj = (student_out * teacher_flat).mean(dim=0).cpu().numpy()
    model.train()
    return proj


class CurriculumDataset(Dataset):
    """
    Generates random x in {0,1}^d and returns
       ( inputs , targets ) for the current phase.
    """
    def __init__(self, teacher: TeacherNetwork, phase_defs: list,
                 stage: int = 1, num_samples: int = 10000):
        self.teacher = teacher
        self.phase_defs = phase_defs
        self.stage = stage
        self.num_samples = num_samples

    def set_stage(self, stage: int):
        assert 1 <= stage <= len(self.phase_defs)
        self.stage = stage

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = torch.randint(0, 2, (self.teacher.d,), dtype=torch.float32)
        r = self.teacher.forward(x.unsqueeze(0))
        cfg = self.phase_defs[self.stage - 1]
        inputs = torch.cat([r[l] for l in cfg['input_layers']], dim=1).squeeze(0)
        targets = torch.cat([r[l] for l in cfg['output_layers']], dim=1).squeeze(0)
        return inputs, targets


class StudentMLP(nn.Module):
    """
    MLP: [in_dim] -> [width] x (depth-1) -> [out_dim]
    """
    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int):
        super().__init__()
        layers = []
        dims = [in_dim] + [width] * (depth - 1) + [out_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_and_record(args):
    # Teacher
    teacher = TeacherNetwork(d=args.d)

    # Student architecture defaults
    if args.width is None:
        args.width = 2 * teacher.d
    if args.depth is None:
        args.depth = teacher.L

    # Validate phases
    for phase in args.phases:
        for l in phase['input_layers'] + phase['output_layers']:
            if not (0 <= l <= teacher.L):
                raise ValueError(f"Layer index {l} out of range [0,{teacher.L}]")

    # Dataset & loader
    dataset = CurriculumDataset(teacher, args.phases,
                                stage=1, num_samples=args.dataset_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # total teacher neurons
    tot_neurons = sum(teacher.d // (2**l) for l in range(teacher.L + 1))
    in_dim = tot_neurons
    out_dim = tot_neurons

    # Student
    student = StudentMLP(in_dim=in_dim,
                         out_dim=out_dim,
                         width=args.width,
                         depth=args.depth).to(args.device)

    optimizer = optim.Adam(student.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # Records
    all_train_loss = []
    all_final_loss = [] if args.record_final else None
    all_outputs = [] if args.record_all_outputs else None
    all_teacher_proj = [] if args.record_teacher_projections else None

    stage = 1
    for step in range(1, args.total_steps + 1):
        x_in, y = next(iter(loader))
        x_in, y = x_in.to(args.device), y.to(args.device)

        logits = student(x_in)
        loss = criterion(logits, y)

        optimizer.zero_grad(); loss.backward(); optimizer.step()
        all_train_loss.append(loss.item())

        # record outputs
        if all_outputs is not None and step % args.record_outputs_every_number_of_steps == 0:
            means = logits.detach().cpu().mean(dim=0).numpy()
            all_outputs.append((step, means))

        # final-target loss
        if args.record_final:
            x_full = torch.randint(0,2,(args.batch_size, teacher.d),dtype=torch.float32,device=args.device)
            y_full = teacher.forward(x_full)[-1]
            pred_full = student(x_full)
            all_final_loss.append(criterion(pred_full, y_full).item())

        # teacher neuron projections
        if all_teacher_proj is not None and step % args.teacher_proj_every == 0:
            proj = compute_teacher_projections(
                student, teacher, args.device, args.teacher_proj_n_samples
            )
            all_teacher_proj.append((step, proj))

        # phase switch
        if loss.item() < args.phases[stage-1].get('threshold', args.switch_threshold):
            if stage < len(args.phases):
                stage += 1
                print(f"--- switching to phase {stage} at step {step} ---")
                dataset.set_stage(stage)
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Save & plot
    os.makedirs(args.save_dir, exist_ok=True)
    np.save(os.path.join(args.save_dir,'train_loss.npy'), np.array(all_train_loss))
    if all_final_loss is not None:
        np.save(os.path.join(args.save_dir,'final_loss.npy'), np.array(all_final_loss))
    if all_outputs is not None:
        np.save(os.path.join(args.save_dir,'all_outputs.npy'), np.array(all_outputs, dtype=object))
    if all_teacher_proj is not None:
        np.save(os.path.join(args.save_dir,'teacher_proj.npy'), np.array(all_teacher_proj, dtype=object))
    torch.save(student.state_dict(), os.path.join(args.save_dir,'student.pth'))

    plt.figure(); plt.plot(all_train_loss)
    plt.xlabel('step'); plt.ylabel('current-target loss')
    plt.savefig(os.path.join(args.save_dir,'train_loss.png'))
    if all_final_loss is not None:
        plt.figure(); plt.plot(all_final_loss)
        plt.xlabel('step'); plt.ylabel('final-target loss')
        plt.savefig(os.path.join(args.save_dir,'final_loss.png'))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--d', type=int, default=8,
                   help='input dimension (power of 2)')
    p.add_argument('--width', type=lambda v: int(v) if v != 'None' else None,
                   default=None,
                   help='hidden width (defaults to 2*d)')
    p.add_argument('--depth', type=lambda v: int(v) if v != 'None' else None,
                   default=None,
                   help='MLP depth (defaults to log2(d))')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--total_steps', type=int, default=5000)
    p.add_argument('--switch_threshold', type=float, default=1e-2)
    p.add_argument('--dataset_size', type=int, default=10000)
    p.add_argument('--save_dir', type=str, default='./results_mlp')
    p.add_argument('--record_final', action='store_true')
    p.add_argument('--record_all_outputs', action='store_true',
                   help='record mean of all output dims every number of steps')
    p.add_argument('--record_outputs_every_number_of_steps', type=int, default=500,
                   help='interval (in steps) for recording all outputs')
    p.add_argument('--record_teacher_projections', action='store_true',
                   help='record student→teacher neuron projections every interval')
    p.add_argument('--teacher_proj_every', type=int, default=500,
                   help='interval (in steps) for teacher projections')
    p.add_argument('--teacher_proj_n_samples', type=int, default=2000,
                   help='samples for teacher projection estimate')
    args = p.parse_args()
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return args


if __name__ == '__main__':
    args = parse_args()
    random.seed(args.d)
    np.random.seed(args.d)
    torch.manual_seed(args.d)
    train_and_record(args)
