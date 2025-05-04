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

#check that the output is correctly aligned (i.e. final loss sould be computed against s[L][0])

# =============================================================================
# Utility functions for saving/loading and plotting
# =============================================================================
def save_results_dict(path: str, results: dict):
    torch.save(results, path)

def load_results_dict(path: str) -> dict:
    return torch.load(path)


def plot_losses(train_loss, final_loss, switch_steps, save_dir):
    plt.figure()
    plt.plot(train_loss, label='Phase-specified MSE Loss')
    plt.plot(final_loss, label='Final-target Loss')
    for s in switch_steps:
        plt.axvline(x=s, linestyle='--', color='gray')
    plt.xlabel('Training Step')
    plt.ylabel('MSE Loss')
    plt.title('MSE Loss vs Steps')
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(save_dir, 'loss_comparison.png')
    plt.savefig(out_path, bbox_inches='tight')
    print(f"Saved loss comparison plot to {out_path}")


def plot_teacher_projections(teacher_proj, teacher, switch_steps, save_dir):
    steps = [s for s, vec in teacher_proj]
    proj_arr = np.stack([vec for _, vec in teacher_proj])
    L = teacher.L
    plt.figure()
    for l in range(L+1):
        plt.plot(steps, proj_arr[:, l], label=f'r[{l}][0]')
    for s in switch_steps:
        plt.axvline(x=s, linestyle='--', color='gray')
    plt.xlabel('Step')
    plt.ylabel('E[f * r[l][0]]')
    plt.title('Raw Projection of f onto Teacher Neurons')
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(save_dir, 'teacher_projections_raw.png')
    plt.savefig(out_path, bbox_inches='tight')
    print(f"Saved raw projections plot to {out_path}")


def plot_teacher_projections_directional(teacher_proj_dir, teacher, switch_steps, save_dir):
    steps = [s for s, vec in teacher_proj_dir]
    proj_arr = np.stack([vec for _, vec in teacher_proj_dir])
    L = teacher.L
    plt.figure()
    for l in range(L+1):
        plt.plot(steps, proj_arr[:, l], label=f'r[{l}][0]')
    for s in switch_steps:
        plt.axvline(x=s, linestyle='--', color='gray')
    plt.xlabel('Step')
    plt.ylabel('Correlation')
    plt.title('Directional Projection of f onto Teacher Neurons')
    plt.legend()
    plt.grid(True)
    out_path = os.path.join(save_dir, 'teacher_projections_directional.png')
    plt.savefig(out_path, bbox_inches='tight')
    print(f"Saved directional projections plot to {out_path}")


# =============================================================================
# Network and Dataset Definitions
# =============================================================================
class TeacherNetwork:
    def __init__(self, d: int):
        assert (d & (d-1)) == 0, "d must be a power of two"
        self.d = d
        self.L = int(math.log2(d))

    def forward(self, x: torch.Tensor):
        r = [None] * (self.L + 1)
        r[0] = x
        for l in range(1, self.L + 1):
            prev = r[l-1]
            a = prev[:, 0::2]
            b = prev[:, 1::2]
            r[l] = a * b
        return r

class CurriculumDataset(Dataset):
    def __init__(self, teacher: TeacherNetwork, phase_defs: list,
                 stage: int = 1, num_samples: int = 10000):
        self.teacher = teacher
        self.phase_defs = phase_defs
        self.stage = stage
        self.num_samples = num_samples
        self.tot_flat = sum(teacher.d // (2**l) for l in range(teacher.L + 1))
        self.offsets = [0] * (teacher.L + 1)
        for l in range(1, teacher.L + 1):
            self.offsets[l] = self.offsets[l-1] + teacher.d // (2**(l-1))

    def set_stage(self, stage: int):
        assert 1 <= stage <= len(self.phase_defs)
        self.stage = stage

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = 2*torch.randint(0, 2, (self.teacher.d,), dtype=torch.float32) - 1
        r = self.teacher.forward(x.unsqueeze(0))
        cfg = self.phase_defs[self.stage-1]
        full_in = torch.zeros(self.tot_flat, dtype=torch.float32)
        full_tgt = torch.zeros(self.tot_flat, dtype=torch.float32)
        for l in cfg['input_layers']:
            seg = r[l].squeeze(0); st = self.offsets[l]
            full_in[st:st+seg.numel()] = seg
        for l in cfg['output_layers']:
            seg = r[l].squeeze(0); st = self.offsets[l]
            full_tgt[st:st+seg.numel()] = seg
        return full_in, full_tgt

class StudentMLP(nn.Module):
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

def compute_teacher_projections(model, teacher, device, n_samples=2000, input_layers=[0]):
    model.eval()
    X = 2*torch.randint(0, 2, (n_samples, teacher.d), dtype=torch.float32, device=device) - 1
    with torch.no_grad():
        r_list = teacher.forward(X)
        masked = []
        for ℓ, feat in enumerate(r_list):
            if ℓ in input_layers:
                masked.append(feat)
            else:
                masked.append(torch.zeros_like(feat))
        flat = torch.cat(masked, dim=1)
        out = model(flat)
        offset_L = sum(teacher.d // (2**l) for l in range(teacher.L))
        out_l0 = out[:, offset_L]
        raw = []
        for ℓ in range(teacher.L+1):
            proj = (out_l0 * r_list[ℓ][:,0]).mean().item()
            raw.append(proj)
        var = (out_l0**2).mean().item()
        dir_proj = [r / math.sqrt(var + 1e-12) for r in raw]
    model.train()
    return raw, dir_proj


# =============================================================================
# Main training loop with early stopping on final phase
# =============================================================================
def train_and_record(args):
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    teacher = TeacherNetwork(args.d)
    if args.phases is None:
        args.phases = [{'input_layers':[0], 'output_layers':[teacher.L], 'threshold':0.01}]

    dataset = CurriculumDataset(teacher, args.phases, stage=1, num_samples=args.dataset_size)
    offsets = dataset.offsets
    offset_L = offsets[teacher.L]

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        pin_memory=True, num_workers=args.num_workers,
                        multiprocessing_context='fork')

    tot_flat = dataset.tot_flat
    student = StudentMLP(in_dim=tot_flat, out_dim=tot_flat,
                         width=(args.width or 2*teacher.d),
                         depth=(args.depth or teacher.L)).to(device)
    opt = optim.Adam(student.parameters(), lr=args.lr)

    all_train, all_final = [], []
    all_proj = []
    switch_steps = []
    stage = 1
    phase_start = 1
    loader_iter = iter(loader)

    for step in range(1, args.total_steps+1):
        try:
            x_in, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            x_in, y = next(loader_iter)

        x_in = x_in.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = student(x_in)
        cfg = args.phases[stage-1]
        loss = sum(((logits[:, offsets[l]] - y[:, offsets[l]])**2).mean()
                   for l in cfg['output_layers'])

        opt.zero_grad()
        loss.backward()
        opt.step()

        all_train.append(loss.item())
        out_l0 = logits[:, offset_L]
        tgt_l0 = y[:, offset_L]
        all_final.append(((out_l0 - tgt_l0)**2).mean().item())

        if args.record_teacher_projections and step % args.teacher_proj_every == 0:
            raw, dir_p = compute_teacher_projections(
                student, teacher, device, args.teacher_proj_n_samples
            )
            all_proj.append((step, raw, dir_p))

        # decide whether to switch out of this phase
        switch = False
        if 'threshold' in cfg and loss.item() < cfg['threshold']:
            switch = True
        if 'num_steps' in cfg and (step - phase_start) >= cfg['num_steps']:
            switch = True

        if switch:
            if stage < len(args.phases):
                # go to next phase
                stage += 1
                phase_start = step + 1
                switch_steps.append(step)
                print(f"--- switch to phase {stage} at step {step}")
                dataset.set_stage(stage)
                loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                                    pin_memory=True, num_workers=args.num_workers,
                                    multiprocessing_context='fork')
                loader_iter = iter(loader)
            else:
                # final phase just ended → stop training immediately
                print(f"--- final phase ended at step {step}, stopping training.")
                switch_steps.append(step)
                break

    os.makedirs(args.save_dir, exist_ok=True)
    save_results_dict(os.path.join(args.save_dir, 'results.pt'), {
        'train_loss': all_train,
        'final_loss': all_final,
        'teacher_projections': all_proj,
        'state': student.state_dict()
    })
    print("Saved results.")

    # direct plotting—no slicing needed
    plot_losses(all_train, all_final, switch_steps, args.save_dir)

    if all_proj:
        raw_list = [(s, raw) for s, raw, _ in all_proj]
        dir_list = [(s, d) for s, _, d in all_proj]
        plot_teacher_projections(raw_list, teacher, switch_steps, args.save_dir)
        plot_teacher_projections_directional(dir_list, teacher, switch_steps, args.save_dir)
    else:
        print("No teacher projections recorded; skipping plot.")

    print("All requested plots saved.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--d', type=int, default=8)
    p.add_argument('--width', type=lambda v: int(v) if v!='None' else None, default=None)
    p.add_argument('--depth', type=lambda v: int(v) if v!='None' else None, default=None)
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
