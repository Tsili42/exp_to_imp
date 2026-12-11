"""Per-stage autoregressive final-state accuracy at T=25: 1x vs 4x updates per stage, untied 4-layer vs looped 1x4.
x-axis = curriculum stage (1..25), so 1x and 4x runs align. Run: python looped/plot_x4.py OUT.svg"""
import json, statistics as st, sys
from pathlib import Path

B = Path('/tmp/lor-loop5/seeds10')
COLS = [('4-layer, 2k updates/stage', 'nl-final-t25/retrieved', '*-Vbase'),
        ('4-layer, 8k updates/stage', 'nl-x4-t25/retrieved', '*'),
        ('looped 1x4, 2k updates/stage', 'se/retrieved', 'C*-T25-L4-*'),
        ('looped 1x4, 8k updates/stage', 'nl-x4loop-t25/retrieved', '*')]


def load(d, pat):
    runs = {}
    for f in sorted((B / d).glob(pat + '/metrics.jsonl')):
        ev = [json.loads(l) for l in open(f)]; c = ev[0]['config']
        if c['T'] != 25: continue
        se = [e for e in ev if e['event'] == 'stage_eval']; assert len(se) == 25
        runs.setdefault(c['n'], []).append([(e['stage'], e['id']['paper_acc'], e['ood']['paper_acc']) for e in se])
    return runs


W, H, ml, mt, pw, ph, gx, gy = 1260, 560, 60, 100, 270, 170, 30, 70
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica,Arial,sans-serif">',
       f'<rect width="{W}" height="{H}" fill="white"/>',
       '<text x="60" y="28" font-size="18" font-weight="600">T = 25: autoregressive final-state accuracy at the end of each stage</text>',
       '<text x="60" y="50" font-size="13" fill="#555">Blue: uniform inputs. Orange: shifted (p = 0.8). Thin: seeds. Thick: mean. Dotted: chance. x: curriculum stage.</text>']
for ci, (title, d, pat) in enumerate(COLS):
    runs = load(d, pat)
    for ri, n in enumerate((3, 5)):
        x0 = ml + ci * (pw + gx); y0 = mt + ri * (ph + gy); R = runs[n]
        X = lambda k: x0 + pw * (k - 1) / 24; Y = lambda a: y0 + ph * (1 - a)
        out.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#ccc"/>')
        out.append(f'<line x1="{x0}" x2="{x0+pw}" y1="{Y(1/n)}" y2="{Y(1/n)}" stroke="#888" stroke-dasharray="2,3"/>')
        for idx, col in ((1, '#1f6fb4'), (2, '#e07b1a')):
            for r in R:
                out.append('<polyline points="' + ' '.join(f'{X(p[0]):.1f},{Y(p[idx]):.1f}' for p in r) +
                           f'" fill="none" stroke="{col}" stroke-opacity="0.22"/>')
            out.append('<polyline points="' + ' '.join(f'{X(k+1):.1f},{Y(st.mean(r[k][idx] for r in R)):.1f}' for k in range(25)) +
                       f'" fill="none" stroke="{col}" stroke-width="2.6"/>')
        out.append(f'<text x="{x0}" y="{y0-8}" font-size="12.5" font-weight="600">C{n}, {title} <tspan font-weight="400" fill="#555">({len(R)})</tspan></text>')
        for v in (0, 0.5, 1):
            out.append(f'<text x="{x0-5}" y="{Y(v)+4}" font-size="10" text-anchor="end" fill="#555">{v:g}</text>')
        if ri == 1:
            for k in (1, 13, 25):
                out.append(f'<text x="{X(k)}" y="{y0+ph+15}" font-size="10" text-anchor="middle" fill="#555">{k}</text>')
out.append('</svg>')
Path(sys.argv[1]).write_text('\n'.join(out))
