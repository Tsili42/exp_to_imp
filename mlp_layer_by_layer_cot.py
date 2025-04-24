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


def save_results_dict(path: str, results: dict):
    torch.save(results, path)

def load_results_dict(path: str) -> dict:
    return torch.load(path)


class TeacherNetwork:
    def __init__(self, d: int):
        assert (d & (d-1)) == 0, "d must be power of two"
        self.d = d
        self.L = int(math.log2(d))

    def forward(self, x: torch.Tensor):
        r = [None] * (self.L + 1)
        r[0] = x
        for l in range(1, self.L+1):
            prev = r[l-1]
            r[l] = prev[:, 0::2] * prev[:, 1::2]
        return r


class CurriculumDataset(Dataset):
    def __init__(self, teacher: TeacherNetwork, phase_defs: list,
                 stage: int = 1, num_samples: int = 10000):
        self.teacher = teacher
        self.phase_defs = phase_defs
        self.stage = stage
        self.num_samples = num_samples
        # total flattened size across all layers
        self.tot_flat = sum(teacher.d // (2**l) for l in range(teacher.L+1))
        # compute offsets for each layer in the flattened vector
        self.offsets = [0] * (teacher.L+1)
        for l in range(1, teacher.L+1):
            self.offsets[l] = self.offsets[l-1] + teacher.d // (2**(l-1))

    def set_stage(self, stage: int):
        assert 1 <= stage <= len(self.phase_defs)
        self.stage = stage

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = torch.randint(0,2,(self.teacher.d,),dtype=torch.float32)
        r = self.teacher.forward(x.unsqueeze(0))
        cfg = self.phase_defs[self.stage-1]
        # build full input vector, zero elsewhere
        full_in = torch.zeros(self.tot_flat, dtype=torch.float32)
        for l in cfg['input_layers']:
            seg = r[l].squeeze(0)
            st = self.offsets[l]
            full_in[st:st+seg.size(0)] = seg
        # build full target vector similarly
        full_tgt = torch.zeros(self.tot_flat, dtype=torch.float32)
        for l in cfg['output_layers']:
            seg = r[l].squeeze(0)
            st = self.offsets[l]
            full_tgt[st:st+seg.size(0)] = seg
        return full_in, full_tgt


class StudentMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int):
        super().__init__()
        layers = []
        dims = [in_dim] + [width] * (depth - 1) + [out_dim]
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def compute_teacher_projections(model, teacher, device, n_samples=2000):
    model.eval()
    X = torch.randint(0,2,(n_samples, teacher.d), dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(X.new_zeros((n_samples, sum(teacher.d//(2**l) for l in range(teacher.L+1)))))
        r_list = teacher.forward(X)
        flat = torch.cat(r_list, dim=1)
        proj = (out * flat).mean(dim=0)
    model.train()
    return proj.cpu().numpy()


def train_and_record(args):
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    teacher = TeacherNetwork(d=args.d)
    width = args.width or 2*teacher.d
    depth = args.depth or teacher.L

    if args.phases is None:
        args.phases = [{'input_layers':[0], 'output_layers':[teacher.L], 'threshold':0.01}]

    dataset = CurriculumDataset(teacher, args.phases, stage=1, num_samples=args.dataset_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        pin_memory=True, num_workers=args.num_workers)

    tot_flat = dataset.tot_flat
    student = StudentMLP(in_dim=tot_flat, out_dim=tot_flat,
                         width=width, depth=depth).to(device)

    opt = optim.Adam(student.parameters(), lr=args.lr)
    crit = nn.BCEWithLogitsLoss()

    all_train, all_final, all_proj = [], [], []
    stage = 1
    for step in range(1, args.total_steps+1):
        x_in, y = next(iter(loader))
        x_in, y = x_in.to(device), y.to(device)

        logits = student(x_in)
        loss = crit(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
        all_train.append(loss.item())

        if args.record_teacher_projections and step % args.teacher_proj_every == 0:
            proj = compute_teacher_projections(student, teacher, device, args.teacher_proj_n_samples)
            all_proj.append((step, proj))

        if loss.item() < args.phases[stage-1]['threshold'] and stage < len(args.phases):
            stage += 1
            print(f"--- switch to phase {stage} at step {step}")
            dataset.set_stage(stage)
            loader = DataLoader(dataset, batch_size=args.batch_size,
                                shuffle=True, pin_memory=True,
                                num_workers=args.num_workers)

    results = {
        'train_loss': all_train,
        'final_loss': all_final,
        'teacher_projections': all_proj,
        'state': student.state_dict()
    }
    os.makedirs(args.save_dir, exist_ok=True)
    save_results_dict(os.path.join(args.save_dir, 'results.pt'), results)
    print("Saved results.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--d', type=int, default=8)
    p.add_argument('--width', type=lambda v: int(v) if v!='None' else None, default=None,
                   help='hidden width (defaults to 2*d)')
    p.add_argument('--depth', type=lambda v: int(v) if v!='None' else None, default=None,
                   help='MLP depth (defaults to log2(d))')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--total_steps', type=int, default=5000)
    p.add_argument('--dataset_size', type=int, default=10000)
    p.add_argument('--save_dir', type=str, default='./results_mlp')
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--record_teacher_projections', action='store_true')
    p.add_argument('--teacher_proj_every', type=int, default=500)
    p.add_argument('--teacher_proj_n_samples', type=int, default=2000)
    p.add_argument('--phases', type=lambda s: eval(s), default=None)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    random.seed(args.d); np.random.seed(args.d); torch.manual_seed(args.d)
    train_and_record(args)
    print("Training complete.")
