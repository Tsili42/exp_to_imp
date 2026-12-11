"""Stage-end AUTOREGRESSIVE final-state accuracy curves, NextLat vs baseline (untied 4-layer, no looping).
Columns: variant (run-directory suffix -V<name>); rows: (automaton, T).

At the end of every stage the model greedily decodes from the symbols and q0 (no teacher states); accuracy = the token
just before the first EOS equals q_T (`paper_acc` of looped/data.py:evaluate), on 1,024 sequences per stage, uniform
(blue) and shifted p = 0.8 (orange). Thin: seeds; thick: mean over seeds. Run: python looped/plot_nextlat.py OUT.svg RUNS_DIR [RUNS_DIR ...]
"""
import gzip, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'results'
WORK = Path('/tmp/lor-loop5')


def sources():
    for root in sys.argv[2:]:
        yield from sorted(Path(root).glob('*/metrics.jsonl'))
    return
    """Yield (n, T, loops, seed, path) for every available uniform-trained plain run."""
    for p in sorted((HERE / 'seeds10' / 'metrics').glob('*.jsonl.gz')):
        yield p
    # T = 25, seeds 42-44: uniform arms of the earlier OOD studies.
    for pat in ('split4-c3/ood-files/C3-T25-tied4-left-s4[234]-uniform.jsonl',
                'split4-c5/ood-files/C5-T25-tied4-left-s4[234]-uniform.jsonl',
                'depth10/retrieved/C?-T25-tied10-left-s4[234]-uniform.jsonl',
                'depth25/retrieved/C?-T25-tied25-left-s4[234]-uniform.jsonl'):
        yield from sorted(WORK.glob(pat))


def load():
    runs = {}
    for p in sources():
        opener = gzip.open if p.suffix == '.gz' else open
        with opener(p, 'rt') as f:
            ev = [json.loads(l) for l in f]
        c = ev[0]['config']
        assert c['curriculum'] == 'left' and c['train_distribution'] == 'uniform' and c['dropout'] == 0.1
        assert c.get('input_injection', 'none') == 'none' and c.get('experts', 0) == 0 and c.get('loop_norm', 'none') == 'none'
        assert c['arch'] == 'untied'
        variant = p.parent.name.split('-V')[-1]
        assert c['stage_eval'] >= 1
        pr = [e for e in ev if e['event'] == 'stage_eval']
        assert [e['stage'] for e in pr] == list(range(1, c['T'] + 1))
        key = (c['n'], c['T'], variant, c['seed'])
        assert key not in runs
        runs[key] = [(e['step'], e['id']['paper_acc'], e['ood']['paper_acc']) for e in pr]
    return runs


def svg(runs):
    W, H, ml, mt, pw, ph, gx, gy = 900, 1040, 70, 100, 360, 180, 45, 55
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           '<text x="70" y="28" font-size="18" font-weight="600">Untied 4-layer transformer, left removal: '
           'autoregressive final-state accuracy per stage</text>',
           '<text x="70" y="50" font-size="13" fill="#555">Blue: uniform inputs. Orange: shifted inputs (p = 0.8). '
           'Thin: individual seeds. Thick: mean over seeds. Dotted: chance.</text>']
    rows = [(3, 15), (5, 15), (3, 25), (5, 25)]
    for r, (n, T) in enumerate(rows):
        for cidx, L in enumerate(sorted({k[2] for k in runs}, key=lambda v: v != 'base')):
            x0 = ml + cidx * (pw + gx); y0 = mt + r * (ph + gy)
            seeds = sorted(s for (a, b, c, s) in runs if (a, b, c) == (n, T, L))
            X = lambda step: x0 + pw * step / 50000
            Y = lambda acc: y0 + ph * (1 - acc)
            out.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#ccc"/>')
            for v in (0.25, 0.5, 0.75):
                out.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(v)}" y2="{Y(v)}" stroke="#eee"/>')
            out.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(1/n)}" y2="{Y(1/n)}" stroke="#888" stroke-dasharray="2,3"/>')
            for idx, col in ((1, '#1f6fb4'), (2, '#e07b1a')):
                for s in seeds:
                    pts = ' '.join(f'{X(p[0]):.1f},{Y(p[idx]):.1f}' for p in runs[n, T, L, s])
                    out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-opacity="0.22" stroke-width="1"/>')
                med = [(runs[n, T, L, seeds[0]][k][0], st.mean(runs[n, T, L, s][k][idx] for s in seeds))
                       for k in range(T)]
                pts = ' '.join(f'{X(a):.1f},{Y(b):.1f}' for a, b in med)
                out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.6"/>')
            label = 'no NextLat' if L == 'base' else ('NextLat (λh=1, λKL=0.1)' if L == 'h1kl01' else 'NextLat ' + L)
            out.append(f'<text x="{x0}" y="{y0-8}" font-size="14" font-weight="600">C{n}, T = {T}, {label} '
                       f'<tspan font-weight="400" fill="#555">({len(seeds)} seeds)</tspan></text>')
            for v in (0, 0.5, 1):
                out.append(f'<text x="{x0-6}" y="{Y(v)+4}" font-size="11" text-anchor="end" fill="#555">{v:g}</text>')
            if r == len(rows) - 1:
                for k in (0, 25000, 50000):
                    out.append(f'<text x="{X(k)}" y="{y0+ph+16}" font-size="11" text-anchor="middle" fill="#555">{k//1000}k</text>')
                out.append(f'<text x="{x0+pw/2}" y="{y0+ph+34}" font-size="12" text-anchor="middle" fill="#333">training updates</text>')
    out.append('</svg>')
    return '\n'.join(out)


if __name__ == '__main__':
    runs = load()
    Path(sys.argv[1]).write_text(svg(runs))
    from collections import Counter
    print(sorted(Counter((n, T, L) for n, T, L, s in runs).items()))
