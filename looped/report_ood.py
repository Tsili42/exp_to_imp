"""Build the T=25 matched-seed OOD report from complete JSONL logs (no torch).

From the repository root: python -m looped.report_ood RUN_ROOT OUTPUT_DIR
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape


NS, ARMS, SEEDS = (3, 5), ('uniform', 'broad'), (42, 43, 44)
CELLS = tuple(itertools.product(NS, ARMS, SEEDS))
LAWS = ('uniform', '0.2', '0.4', '0.6', '0.8')
REGIONS = ('prefix_only', 'suffix_only', 'both')
ZS = (-2, -1, 0, 1, 2)
STAGES = tuple(range(1, 26))
RATES = ('paper_acc', 'strict_acc', 'first_acc', 'eos_rate')
METRICS = (*RATES, 'mean_emitted_length')
CONDITIONS = {('region', None, 'uniform'),
              *(('region', p, region) for region in REGIONS for p in (.2, .8)),
              *(('fixed_sum', z) for z in ZS), *(('fixed_drift', z) for z in ZS if z)}


def check(test, message):
    if not test:
        raise ValueError(str(message))


def one(rows, event):
    values = [r for r in rows if r['event'] == event]
    check(len(values) == 1, f'expected one {event}, got {len(values)}')
    return values[0]


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def integer_count(value, maximum):
    check(type(value) is int and 0 <= value <= maximum, f'invalid count {value}/{maximum}')
    return value


def measure(f, m, n, k, examples):
    """Return condition key and one CSV row, retaining unsupported z on the grid."""
    check(m['k'] == k, 'measurement stage does not match event')
    hits, total, acc = m['correct'], m['n_eval'], m['acc']
    integer_count(total, examples)
    integer_count(hits, total)
    sigma = math.sqrt(k*(n*n-1)/12)
    mu = k*(n-1)/2
    d = dict(family=f, k=k, hits=hits, total=total, acc=acc, skip_reason=None)
    if f == 'region':
        p, reg = m['p'], m['region']
        key = (f, p, reg)
        d.update(p=p, region=reg, identical_to=m['identical_to'])
        for name in ('pred_flips', 'correct_to_wrong', 'wrong_to_correct'):
            d[name] = integer_count(m[name], total)
        check(total and close(m['pred_flip_rate'], d['pred_flips']/total), 'invalid flip rate')
        d['pred_flip_rate'] = m['pred_flip_rate']
        d['expected_z'] = 0 if reg in ('uniform', 'suffix_only') else (p-.5)*k*(n-1)/sigma
    else:
        z = m['z']
        key = (f, z)
        d['z'] = z
        target = mu + z*sigma
        if f == 'fixed_sum':
            skipped = m['skip_reason'] is not None
            check((m['n'], m['T']) == (n, 25) and close(m['target_sum'], target), 'fixed_sum config')
            d.update(target_sum=target, skip_reason=m['skip_reason'])
            sums, zs, counts = (m[x] for x in ('sums_by_residue', 'realized_z_by_residue', 'n_by_residue'))
            check(all(len(a) == (0 if skipped else n) for a in (sums, zs, counts)), 'residue lengths')
            check(skipped == (target < -1e-10 or target > 2*mu+1e-10), 'fixed_sum support')
            for i, (s, actual_z, count) in enumerate(zip(sums, zs, counts)):
                check(0 <= s <= 2*mu and s % n == i and close((s-mu)/sigma, actual_z), 'realized sum/z')
                integer_count(count, total)
            check(sum(counts) == total and (not counts or max(counts)-min(counts) <= 1), 'residue balance')
            for name in ('sums_by_residue', 'realized_z_by_residue', 'n_by_residue'):
                d[name] = json.dumps(m[name], separators=(',', ':'))
            if total:
                d['mean_raw_prefix_sum'] = sum(s*c for s, c in zip(sums, counts))/total
        elif f == 'fixed_drift':
            pk = m['p_k']
            check(close(pk, .5 + z*sigma/(k*(n-1))) and m['skipped'] == (not 0 <= pk <= 1), 'fixed_drift p/support')
            d.update(p_k=pk, expected_z=z, target_sum=target,
                     skip_reason='p_outside_support' if m['skipped'] else None)
        else:
            raise ValueError(f'unknown diagnostic family {f}')
    check(key in CONDITIONS, f'unexpected condition {key}')
    check((total == 0 and d['skip_reason'] and acc is None) or
          (not d['skip_reason'] and total == examples and close(acc, hits/total)), f'counts/accuracy at {key}')
    if f != 'fixed_sum':
        d['mean_raw_prefix_sum'] = m['mean_raw_prefix_sum']
    if total:
        raw = d['mean_raw_prefix_sum']
        check(0 <= raw <= 2*mu, 'impossible mean prefix sum')
        d['mean_realized_z'] = (raw-mu)/sigma
    return key, d


def load_run(path):
    with path.open(encoding='utf8') as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    setups = [r for r in rows if r['event'] == 'setup']
    check(setups, 'missing setup')
    cfg = setups[0]['config']
    if cfg['seed'] == 88:
        return None
    n, arm, seed = cfg['n'], cfg['train_distribution'], cfg['seed']
    cell = (n, arm, seed)
    check(cell in CELLS, f'unexpected {cell}')
    check(cfg['loops'] in (4, 10, 25), 'expected 4, 10 or 25 passes')
    expected = dict(T=25, ood_diagnostics=True, curriculum='left', layers_per_loop=1, arch='tied')
    check(all(cfg[k] == v for k, v in expected.items()), 'not a single tied block with left T25 diagnostics')
    check(len({r['run'] for r in rows}) == 1, 'multiple run names')
    check(setups[0]['done'] == 0 and all(s['config'] == cfg and s['unique_blocks'] == 1 and
          s['unrolled_depth'] == cfg['loops'] for s in setups), 'invalid architecture or resume configuration')
    steps, eval_n, probe_n = (cfg[k] for k in ('steps', 'eval_examples', 'probe_examples'))
    check(steps >= 25 and min(eval_n, probe_n) > 0, 'invalid counts')
    base, extra = divmod(steps, 25)
    ends = [i*base + max(0, i-25+extra) for i in range(26)]
    common = dict(n=n, arm=arm, seed=seed, loops=cfg['loops'])
    diagnostics = {}
    seen = {'stage': set(), 'probe': set()}
    for r in rows:
        event = r['event']
        if event not in (*seen, 'ood_diagnostic'):
            continue
        k = r['stage']
        check(k in STAGES and r['step'] == ends[k-(event == 'stage')], f'{event} stage/step mismatch at {k}')
        if event in seen:
            check(k not in seen[event], f'duplicate {event} {k}')
            seen[event].add(k)
        else:
            key, d = measure(r['family'], r['measurement'], n, k, probe_n)
            key = (k, *key)
            check(key not in diagnostics, f'duplicate {key}')
            diagnostics[key] = {**common, 'step': r['step'], **d}
    check(all(v == set(STAGES) for v in seen.values()), 'missing stage transition or first-state probe')
    missing = {(k, *key) for k in STAGES for key in CONDITIONS} - diagnostics.keys()
    check(not missing, f'missing {len(missing)} diagnostics; first: {min(map(str, missing), default="")}')
    for k in STAGES:
        ref = diagnostics[k, 'region', None, 'uniform']
        for p in (.2, .8):
            for reg in REGIONS:
                d = diagnostics[k, 'region', p, reg]
                check(d['hits'] == ref['hits']-d['correct_to_wrong']+d['wrong_to_correct'], 'paired decomposition')
                if reg == 'suffix_only':
                    check(d['pred_flips'] >= d['correct_to_wrong'] + d['wrong_to_correct'], 'suffix flip count')
                    if k == 25:
                        check(not d['pred_flips'] and d['hits'] == ref['hits'], 'nonempty suffix effect at 25')
    final, sweep = one(rows, 'final'), one(rows, 'bias_sweep')
    scores = sweep['scores']
    check(set(scores) == set(LAWS), 'incomplete final test distributions')
    check(final['id'] == scores['uniform'] and final['ood'] == scores['0.8'], 'final/sweep mismatch')
    check(all((r['step'], r['stage'], r['examples_per_distribution']) == (steps, 25, eval_n)
              for r in (sweep, final)), 'invalid final denominator/step/stage')
    finals = {}
    for law in LAWS:
        s = scores[law]
        d = {**common, 'law': law, 'total': eval_n, **{m: s[m] for m in METRICS}}
        for m in RATES:
            hits = round(eval_n*s[m])
            integer_count(hits, eval_n)
            check(close(hits/eval_n, s[m]), f'{m} does not represent integer count')
            d[m.replace('_acc','').replace('_rate','')+'_hits'] = hits
        check(1 <= s['mean_emitted_length'] <= 251, 'invalid greedy length')
        finals[law] = d
    return cell, cfg, finals, diagnostics


def load(root):
    files = sorted(set(root.glob('*.jsonl')) | set(root.rglob('metrics.jsonl')))
    configs, F, D = {}, {}, {}
    for path in files:
        if 'smoke' in str(path.relative_to(root)).lower():
            continue
        try:
            run = load_run(path)
        except (KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
            raise ValueError(f'{path}: {exc}') from exc
        if run is None:
            continue
        cell, cfg, finals, diagnostics = run
        check(cell not in configs, f'{path}: duplicate run {cell}')
        configs[cell] = cfg
        F.update({(*cell, law): r for law, r in finals.items()})
        D.update({(*cell, *key): r for key, r in diagnostics.items()})
    check(set(configs) == set(CELLS), f'missing runs: {sorted(set(CELLS) - configs.keys())}')
    def shared(c):
        return {k:v for k,v in c.items() if k not in ('n', 'seed', 'train_distribution')}
    check(all(shared(c) == shared(configs[CELLS[0]]) for c in configs.values()), 'nonmatched training/evaluation settings')
    return configs[CELLS[0]], F, D


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


COLORS = ('#34546d', '#c34e23', '#008478', '#895aa0')


def figure(path, title, subtitle, labels, panels, get, kmax):
    """Small multiples: rows are (arm, measurement), columns are individual seeds."""
    W, H = 1040, 112 + 161*len(panels)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
             f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="system-ui, sans-serif" fill="#243649">']
    def text(x, y, s, size=13, anchor='start'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{escape(str(s))}</text>')
    text(18, 28, title, 21)
    text(18, 51, subtitle, 14)
    for i, label in enumerate(labels):
        x = 18 + 240*i
        lines.append(f'<path d="M{x} 74 h22" stroke="{COLORS[i]}" stroke-width="3"/>')
        text(x+29, 78, label)
    for row, (arm, metric, label) in enumerate(panels):
        for col, seed in enumerate(SEEDS):
            x, y, w, h = 47+340*col, 120+161*row, 288, 100
            text(x, y-9, f'{arm} · seed {seed} · {label}', 14)
            for tick in (0, 50, 100):
                yt = y+h-tick
                lines.append(f'<path d="M{x} {yt} h{w}" stroke="#dfe6e9"/>')
                text(x-5, yt+4, tick, 11, 'end')
            for k in (1, 8, 16, kmax):
                text(round(x+(k-1)*w/(kmax-1)), y+h+17, k, 12, 'middle')
            for i in range(len(labels)):
                pts = []
                for k in range(1, kmax+1):
                    v = get(arm, seed, k, metric, i)
                    if v is not None:
                        pts.append(f'{x+(k-1)*w/(kmax-1):.1f},{y+h-v*h:.1f}')
                lines.append(f'<polyline points="{" ".join(pts)}" stroke="{COLORS[i]}" stroke-width="2" stroke-opacity="0.87" fill="none"/>')
    lines.append('</g></svg>')
    path.write_text('\n'.join(lines)+'\n', encoding='utf8')


def plots(out, D):
    for n in NS:
        for p, z in ((.2, -2), (.8, 2)):
            suffix = f'c{n}-p{int(p*10)}.svg'
            def regional(arm, seed, k, metric, i):
                key = ('region', None, 'uniform') if i == 0 else ('region', p, REGIONS[i-1])
                return D[(n, arm, seed, k, *key)][metric]
            panels = [(a, m, label) for a in ARMS for m, label in [('acc', 'accuracy'), ('pred_flip_rate', 'flips')]]
            figure(out/('region-'+suffix), f'C{n} | Which region changes the prediction?   p = {p}',
                   'Horizontal: stage k (1–24, nonempty suffix). Vertical: % correct qₖ or % predictions changed from the paired uniform row.',
                   ('Uniform reference', 'Prefix only', 'Suffix only', 'Both'), panels, regional, 24)
            def distance(arm, seed, k, metric, i):
                key = [('region', None, 'uniform'), ('region', p, 'prefix_only'), ('fixed_sum', z), ('fixed_drift', z)][i]
                return D[(n, arm, seed, k, *key)][metric]
            figure(out/('distance-'+suffix), f'C{n} | Fixed p vs fixed distance   (p = {p}, z = {z:+d})',
                   'Horizontal: stage k. Vertical: first-state accuracy (%). All suffixes uniform. Unsupported early z cells are not plotted.',
                   ('Uniform reference', f'Fixed p = {p} prefix', f'Condition on sums near z = {z}', f'Match mean drift z = {z}'),
                   [(a, 'acc', 'accuracy') for a in ARMS], distance, 25)


def table(header, rows):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in [header, ['---']*len(header), *rows])


def report(out, cfg, F, D):
    def a(n, arm, seed, law):
        return 100*F[n, arm, seed, law]['strict_acc']
    def delta(n, s, law):
        return a(n, 'broad', s, law)-a(n, 'uniform', s, law)
    def x3(values, signed=False):
        return ' / '.join(format(v, '+.1f' if signed else '.1f') for v in values)
    L = ['# Does broader training transfer to held-out symbol biases?',
         f'Matched left-removal runs on C3 and C5, length 25, one block used {cfg["loops"]} times. Broader training keeps 80% of sequences uniform in expectation and samples 10% each from iid Binomial(n−1, .35) or Binomial(n−1, .65), with one component per sequence. None of the four fixed test probabilities is a training component.',
         '## Final greedy accuracy',
         f'Each entry below is a percentage on {cfg["eval_examples"]:,} sequences per test law; each model received {cfg["steps"]:,} updates. Primary metric: **strict direct answer**, the first two generated tokens must be the correct q₂₅ and EOS. [final.csv](final.csv) also includes exact hit counts, the paper metric (correct state immediately before first EOS), first-token accuracy, EOS rate and mean emitted length. No seeds are filtered.']
    gaps = [100*(r['paper_acc']-r['strict_acc']) for r in F.values()]
    n_diff = sum(g != 0 for g in gaps)
    L.append(f'Paper and strict accuracy differ in {n_diff}/60 run × law cells (largest absolute gap {max(map(abs, gaps)):.2f} points).')
    for n in NS:
        cd = [delta(n,s,'uniform') for s in SEEDS]
        edges = [mean(delta(n,s,law) for law in ('0.2','0.8')) for s in SEEDS]
        L.append(f'**C{n}, broad minus uniform** (points; seeds 42 / 43 / 44): clean **{x3(cd, True)}**; mean of the two extreme held-out laws (.2, .8) **{x3(edges, True)}**. The mean weights both shift directions equally; see each direction below.')
    kept = [(n,s) for n in NS for s in SEEDS if min(a(n,arm,s,'uniform') for arm in ARMS) > 95]
    for label, pairs in [('both training arms above 95% on clean', kept),
                         ('at least one arm at or below 95% on clean', [(n,s) for n in NS for s in SEEDS if (n,s) not in kept])]:
        diffs = [mean(delta(n,s,l) for l in ('0.2','0.8')) for n,s in pairs]
        if diffs:
            L.append(f'Among the {len(pairs)} matched counter/seed pairs with {label}, broad training improved the mean of the two extreme laws in {sum(d>0 for d in diffs)}/{len(diffs)} (change range {min(diffs):+.2f} to {max(diffs):+.2f} points).')
    header = ['Counter', 'Training', 'Seed', 'Uniform', 'p=.2', 'p=.4', 'p=.6', 'p=.8']
    L.append(table(header, [[f'C{n}', arm, s, *(f'{a(n,arm,s,l):.2f}' for l in LAWS)] for n,arm,s in CELLS]))
    L.extend(['**Seeds strictly above 95% direct-answer accuracy**, out of three, separately for each test law. The uniform column measures clean success; the others test held-out shifts.',
              table(header[:2]+header[3:], [[f'C{n}', arm, *(sum(a(n,arm,s,l)>95 for s in SEEDS) for l in LAWS)] for n in NS for arm in ARMS]),
              '**Matched changes** (broad minus uniform, percentage points). A run failing the clean threshold remains in all comparisons.',
              table([header[0], *header[2:]], [[f'C{n}', s, *(f'{delta(n,s,l):+.2f}' for l in LAWS)] for n in NS for s in SEEDS]),
              '## Does distance from the uniform prefix distribution explain the stage trend?',
              'The target at stage k is qₖ, not q₂₅. With fixed prefix p, the expected raw-sum shift in uniform standard deviations grows as √k. Two controls use uniform suffixes: **fixed sum** samples uniform prefixes conditional on exact sums chosen near target z, balanced over residues (nearest feasible sum for each residue); **fixed drift** changes binomial pₖ with k to hold the expected z constant, not the realized sum, variance or residue composition. Thus even equal target z does not match the full test laws.',
              'Below: change in first-state accuracy (points) from k=8 to k=24 for the positive shift, each triplet in seed order 42 / 43 / 44. These fixed stages avoid empty suffixes. Full trajectories for both signs distinguish shared trends from seed-specific failures.'])
    rows = []
    for n in NS:
        for arm in ARMS:
            def trend(key):
                return x3((100*(D[(n,arm,s,24,*key)]['acc']-D[(n,arm,s,8,*key)]['acc']) for s in SEEDS), True)
            rows.append([f'C{n}', arm, *(trend(key) for key in [('region',None,'uniform'), ('region',.8,'prefix_only'), ('fixed_sum',2), ('fixed_drift',2)])])
    L.append(table(['Counter','Training','Uniform','p=.8 prefix','Sum z=+2','Mean drift z=+2'], rows))
    declining = stable_sum = stable_drift = 0
    for cell in CELLS:
        for p,z in ((.2,-2), (.8,2)):
            def falls(key):
                return D[(*cell,8,*key)]['acc']-D[(*cell,24,*key)]['acc'] > .05
            if falls(('region',p,'prefix_only')):
                declining += 1
                stable_sum += not falls(('fixed_sum',z))
                stable_drift += not falls(('fixed_drift',z))
    L.append(f'Across both directions, fixed-p prefix accuracy fell by more than 5 points from k=8 to 24 in {declining}/24 run × direction comparisons.' + (f' Among those {declining}, the same-size decline was absent in {stable_sum} with conditioned sums near z=±2 and in {stable_drift} with matched expected drift. The 5-point cutoff is descriptive, not a significance test.' if declining else ' There was no such decline to contrast with either distance control.'))
    L.append('Distance plots: '+ ' · '.join(f'[C{n}, p={p/10}](distance-c{n}-p{p}.svg)' for n in NS for p in (2,8))+'.')
    L.extend(['## Can changing a label-irrelevant suffix change the prediction?',
              'The prefix-only and both-region perturbations can change the correct class. Only suffix-only keeps the identical prefix and label: a paired token flip there demonstrates dependence on this suffix intervention, whereas an accuracy difference can hide offsetting errors and repairs. A low flip rate in an inaccurate run may also reflect a near-constant predictor. k=25 has no suffix; it is excluded from this comparison.',
              'At the midpoint (k=13, p=.8), each triplet gives the three seeds (42 / 43 / 44), in percent. The regional plots give **both** accuracy and paired flips for all perturbations and intermediate stages, at p=.2 and .8.'])
    rows = []
    for n in NS:
        for arm in ARMS:
            def mid(key, metric):
                return x3(100*D[(n,arm,s,13,*key)][metric] for s in SEEDS)
            rows.append([f'C{n}', arm, mid(('region',None,'uniform'),'acc'),
                         *(mid(('region',.8,reg),'acc') for reg in REGIONS), mid(('region',.8,'suffix_only'),'pred_flip_rate')])
    L.append(table(['Counter','Training','Uniform acc.','Prefix acc.','Suffix acc.','Both acc.','Suffix flips'], rows))
    for p in (.2, .8):
        ds = [D[(*cell,13,'region',p,'suffix_only')] for cell in CELLS]
        flips = [100*d['pred_flip_rate'] for d in ds]
        drop = [100*(d['correct_to_wrong']-d['wrong_to_correct'])/d['total'] for d in ds]
        L.append(f'At k=13, p={p} suffix replacements flipped at least one prediction in {sum(v>0 for v in flips)}/12 runs (range {min(flips):.1f}–{max(flips):.1f}% of prompts). The paired net accuracy loss ranged from {min(drop):+.1f} to {max(drop):+.1f} points; positive means more correct-to-wrong than wrong-to-correct.')
    L.append('Regional plots: '+ ' · '.join(f'[C{n}, p={p/10}](region-c{n}-p{p}.svg)' for n in NS for p in (2,8))+'.')
    L.extend(['## Reading and rebuilding the data',
              f'[diagnostic.csv](diagnostic.csv) contains all 4,800 stage conditions, {cfg["probe_examples"]:,} prompts per supported condition. `hits/total` scores the first token against qₖ. Unsupported z has `total=0`, blank accuracy, and a skip reason. Per-residue JSON lists are indexed by residue starting at 0. `mean_realized_z` standardizes the observed mean raw sum using the uniform k-symbol mean and SD; it is not a per-prompt match. `correct_to_wrong` and `wrong_to_correct` are paired counts under each condition’s own label. Prediction flips compare token IDs, not correctness.',
              'From the repository root, run `python -m looped.report_ood RUN_ROOT OUTPUT_DIR`. Input is one complete log per run, either top-level `*.jsonl` files or nested `metrics.jsonl`. Smoke paths and seed 88 are ignored. Errors on missing or duplicate run/condition/step prevent partial grids from being reported as complete.',
              'Shared test draws make arm comparisons matched, but the three training seeds per counter are the replication units. Stage comparisons involve different checkpoints, target lengths, and input laws; these behavioral probes alone do not establish an internal algorithm or isolate a cause of failure.'])
    (out/'README.md').write_text('\n\n'.join(L)+'\n', encoding='utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_root', type=Path)
    p.add_argument('output_dir', type=Path)
    args = p.parse_args()
    cfg, F, D = load(args.run_root)
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/'final.csv', (F[(*c, law)] for c in CELLS for law in LAWS))
    write_csv(out/'diagnostic.csv', sorted(D.values(), key=lambda r:(r['n'], ARMS.index(r['arm']), r['seed'], r['k'], r['family'], r.get('p') or 0, r.get('region',''), r.get('z',0))))
    plots(out, D)
    report(out, cfg, F, D)
    print(f'Validated {len(CELLS)} runs; wrote {len(F)} final cells, {len(D)} diagnostic cells and report to {out}')


if __name__ == '__main__':
    main()
