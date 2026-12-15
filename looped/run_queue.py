"""Run a grid of uniform-trained looped runs as a GPU work queue.

Usage: python -m looped.run_queue ROOT --counters 3 --lengths 15 25 --loops 4 10 25 --seeds 42-51 \
           [--skip T:loops:seeds ...] [--per-gpu 2]

Each run is identical to the uniform arm of looped/run_ood.sh except for T and the seed:
one tied block, left removal, uniform training, OOD diagnostics and final p-sweep.
Longest runs start first. Completed runs (final event present) are skipped; partial ones resume.
"""
import argparse, base64, gzip, hashlib, json, os, subprocess, sys, time
from pathlib import Path

COST = {4: 1, 10: 3, 25: 7}  # rough relative wall time, for longest-first ordering


def seeds(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def done(d):
    m = d / 'metrics.jsonl'
    if not m.exists():
        return False
    lines = m.read_text().splitlines()
    return bool(lines) and json.loads(lines[-1]).get('event') == 'final'


def archive(d):
    """Put results in stdout so the cluster log holds them even if the node's disk is lost:
    one compact RESULT line, then the full metrics.jsonl gzipped in base64 chunks."""
    raw = (d / 'metrics.jsonl').read_bytes()
    ev = [json.loads(l) for l in raw.splitlines()]
    cfg = ev[0]['config']; sweep = [e for e in ev if e['event'] == 'bias_sweep']
    scores = {k: v['strict_acc'] for k, v in sweep[-1]['scores'].items()} if sweep else {}
    print('RESULT ' + json.dumps(dict(run=d.name, n=cfg['n'], T=cfg['T'], loops=cfg['loops'], seed=cfg['seed'],
                                      commit=ev[0].get('commit'), step=ev[-1]['step'], strict=scores)), flush=True)
    enc = base64.b64encode(gzip.compress(raw, mtime=0)).decode(); sha = hashlib.sha256(raw).hexdigest()
    # Leave room for the archive header and longer variant names in a 4 KiB log record.
    parts = [enc[i:i + 3200] for i in range(0, len(enc), 3200)]
    for i, p in enumerate(parts):
        print(f'RUN_ARCHIVE {d.name} {sha} {i} {len(parts)} {p}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--counters', type=int, nargs='+', required=True)
    p.add_argument('--lengths', type=int, nargs='+', required=True)
    p.add_argument('--loops', type=int, nargs='+', required=True)
    p.add_argument('--arch', choices=['tied', 'untied'], default='tied')
    p.add_argument('--also-untied', type=int, nargs='+', choices=sorted(COST), default=[],
                   help='Mix independent-layer controls into a tied queue, e.g. --loops 4 10 25 --also-untied 4. '
                        'Extra runs use U instead of L in their directory names and skip specs.')
    p.add_argument('--final-sweep-only', action='store_true',
                   help='Keep the final p sweep without left-specific region probes (supports right removal).')
    p.add_argument('--seeds', required=True)
    p.add_argument('--experts', type=int, nargs='+', default=[0], help='0 = dense MLP; E>=2 = top-1 MoE with E experts')
    p.add_argument('--variants', default=None,
                   help='JSON object name -> list of extra train.py args; each run is repeated per variant (dir suffix -V<name>)')
    p.add_argument('--skip', nargs='*', default=[], help='T:loops:seedspec runs that already exist elsewhere')
    p.add_argument('--gpus', type=int, default=None)
    p.add_argument('--spread', action='store_true', help='Fill one slot per GPU before starting concurrent runs.')
    p.add_argument('--per-gpu', type=int, default=2)
    p.add_argument('--extra', nargs=argparse.REMAINDER, default=[], help='common train.py args')
    a = p.parse_args()
    if a.also_untied and a.arch != 'tied':
        p.error('--also-untied requires a tied primary queue')
    modes = [(L, a.arch) for L in a.loops] + [(L, 'untied') for L in a.also_untied]
    if len(set(modes)) != len(modes):
        p.error('Duplicate architecture and depth')
    skip = set()
    for s in a.skip:
        T, L, ss = s.split(':')
        arch = 'untied' if L.startswith('U') else a.arch
        skip |= {(int(T), int(L.removeprefix('U')), x, arch) for x in seeds(ss)}
    variants = json.loads(a.variants) if a.variants else {None: []}
    jobs = [(n, T, L, s, e, v, arch) for n in a.counters for T in a.lengths for L, arch in modes for e in a.experts
            for v in variants for s in seeds(a.seeds) if (T, L, s, arch) not in skip]
    jobs.sort(key=lambda j: (-COST[j[2]] * j[1], -j[4]))
    gpus = a.gpus or int(subprocess.check_output(['nvidia-smi', '-L']).decode().count('GPU '))
    slots = [g for g in range(gpus) for _ in range(a.per_gpu)]
    if a.spread:
        slots = list(range(gpus)) * a.per_gpu
    a.root.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(event='queue', jobs=len(jobs), slots=len(slots))), flush=True)
    running, failed = {}, []
    env = dict(os.environ, OMP_NUM_THREADS='1')
    last_beat = 0.0
    while jobs or running:
        if time.time() - last_beat > 60:  # keep the log stream active during long silent stretches
            print(f'HEARTBEAT {time.strftime("%H:%M:%S")} running={len(running)} queued={len(jobs)} failed={len(failed)}', flush=True)
            last_beat = time.time()
        for slot in range(len(slots)):
            if slot in running or not jobs:
                continue
            n, T, L, s, e, v, arch = jobs.pop(0)
            # Preserve legacy single-architecture names (including untied-only queues).
            tag = 'U' if arch != a.arch else 'L'
            run = f'C{n}-T{T}-{tag}{L}' + (f'-E{e}' if e else '') + f'-s{s}'
            d = a.root / (run + (f'-V{v}' if v else ''))
            if done(d):
                continue
            d.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, '-u', '-m', 'looped.train', '--n', str(n), '--T', str(T), '--arch', arch,
                   '--layers-per-loop', '1', '--loops', str(L), '--train-distribution', 'uniform',
                   '--bias-sweep' if a.final_sweep_only else '--ood-diagnostics',
                   '--seed', str(s), '--out', str(d)]
            cmd += (['--experts', str(e)] if e else []) + (['--resume'] if (d / 'last.pt').exists() else []) + a.extra + variants[v]
            log = open(d / 'stdout.log', 'a')
            running[slot] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                              env=dict(env, CUDA_VISIBLE_DEVICES=str(slots[slot]))), d, time.time())
            print(json.dumps(dict(event='start', run=d.name, gpu=slots[slot])), flush=True)
        time.sleep(5)
        for slot, (proc, d, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[slot]
            ok = proc.returncode == 0 and done(d)
            print(json.dumps(dict(event='end', run=d.name, ok=ok, minutes=round((time.time() - t0) / 60, 1))), flush=True)
            if not ok:
                failed.append(d.name)
            else:
                archive(d)
    print(json.dumps(dict(event='queue_done', failed=failed)), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
