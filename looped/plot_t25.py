"""Render all archived T=25 looped runs to three SVG figures (stdlib only).

Run from any directory: python looped/plot_t25.py [OUTPUT_DIR].
Reads recorded metrics only; never loads a checkpoint or starts training.
"""
import json
import math
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
ARMS = [('pilot', '1 block × 4', 'Left removal'),
        ('inductive-t25', '1 block × 4', 'Inductive'),
        ('left-2x4-t25', '2 blocks × 4', 'Left removal')]
STYLES = [(42, '#185b97', ''), (43, '#bc5016', '8 3'), (44, '#21745c', '2 3')]
INFO = {
    'loss': ('Training loss over 50,000 updates', 'Cross-entropy on the retained states and EOS • logarithmic scale',
             'Optimizer updates (thousands)', 'Each point is the logged mean since the previous point (normally 500 updates); no additional smoothing.',
             'Faint vertical guides mark stage boundaries every 2,000 updates. Loss is on the current stage, not a fixed test task.'),
    'uniform': ('When does the next required state stop being predictable?', 'Uniform inputs • end-of-stage first-state accuracy (%)',
                'Curriculum stage k', 'At the end of stage k, predict the state after k inputs as the first new token, given all 25 inputs and the start state. 1,024 sequences per point.',
                'The target changes with k. Only stage 25 tests the final state first; the separate 4,096-example final-answer + EOS test is not a training curve.'),
    'shifted': ('How do the stage transitions generalize to shifted inputs?', 'Shifted inputs • end-of-stage first-state accuracy (%)',
                'Curriculum stage k', 'Same first-state probe; each input symbol is drawn independently from Binomial(n−1, 0.8) for the counter of size n.',
                'Each point uses 1,024 sequences. Dashed horizontal guides show 1/n (chance reference), not the 95% success cutoff.')}
INK = '#203348'; MUTED = '#465b70'; BORDER = '#b9c8d3'; GRID = '#dde5ea'


def load():
    runs = {}
    for src, _, typ in ARMS:
        for p in sorted((RESULTS / src).glob('*-T25-*.jsonl')):
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            setup, = (r for r in rows if r['event'] == 'setup')
            c = setup['config']; seed = c['seed']; n = c['n']
            assert (c['T'], c['loops'], c['arch'], c['steps']) == (25, 4, 'tied', 50000)
            assert c['curriculum'] == ('inductive' if typ == 'Inductive' else 'left')
            assert c.get('layers_per_loop', 1) == (2 if src == 'left-2x4-t25' else 1)
            key = (n, src, seed); assert key not in runs
            t = [r for r in rows if r['event'] == 'train']; probes = [r for r in rows if r['event'] == 'probe']
            assert [r['step'] for r in t] == [1, *range(500, 50001, 500)]
            assert [r['stage'] for r in probes] == list(range(1, 26))
            assert all(r['step'] == 2000*r['stage'] and r['id']['prefix'] == r['ood']['prefix'] == r['stage'] for r in probes)
            runs[key] = {'loss': [(r['step']/1000, r['mean_ce']) for r in t],
                         **{kind: [(r['stage'], 100*r[dist]['acc']) for r in probes] for kind,dist in [('uniform','id'),('shifted','ood')]}}
    assert set(runs) == {(n, src, seed) for n in (3,5) for src,_,_ in ARMS for seed,_,_ in STYLES}
    return runs


def text(x,y,s,size=15,color=INK,anchor='start',weight=400):
    return f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(s))}</text>'


def line(x1,y1,x2,y2,color,width=1,dash=''):
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>'


def panel(runs,kind,n,arm):
    """Draw one panel in local coordinates; same scale in every panel of a figure."""
    src,model,curr = arm; loss = kind == 'loss'
    L,R,U,B = 52,377,43,218
    xx = (lambda v: L+(R-L)*v/50) if loss else (lambda v: L+(R-L)*(v-1)/24)
    yy = (lambda v: B-(B-U)*(math.log10(v)+4.1)/4.65) if loss else (lambda v: B-(B-U)*(v+2)/104)
    parts = [text(0,22,f'C{["₀","₁","₂","₃","₄","₅"][n]}  ·  {model}  ·  {curr}',19,weight=600)]
    xticks = [0,10,20,30,40,50] if loss else [1,5,10,15,20,25]
    for v in (range(2,50,2) if loss else (5,10,15,20)):
        parts.append(line(xx(v),U,xx(v),B,'#edf1f4',0.9))
    yticks = [(1e-4,'10⁻⁴'),(1e-3,'10⁻³'),(.01,'10⁻²'),(.1,'10⁻¹'),(1,'1')] if loss else [(0,'0'),(25,'25'),(50,'50'),(75,'75'),(100,'100')]
    for v,label in yticks:
        y=yy(v);parts.extend([line(L,y,R,y,GRID),text(L-8,y+4,label,13,MUTED,'end')])
    parts.extend([line(L,U,L,B,BORDER),line(L,B,R,B,BORDER)])
    for v in xticks: parts.extend([line(xx(v),B,xx(v),B+4,BORDER),text(xx(v),B+20,v,14,MUTED,'middle')])
    if not loss: parts.append(line(L,yy(100/n),R,yy(100/n),'#7d8993',1.1,'5 4'))
    for seed,color,dash in STYLES:
        coordinates = [(xx(x),yy(y)) for x,y in runs[n,src,seed][kind]]
        assert all(U <= y <= B for _,y in coordinates)
        pts=' '.join(f'{x:.2f},{y:.2f}' for x,y in coordinates)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.05" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash or "none"}" points="{pts}"><title>Seed {seed}</title></polyline>')
    return ''.join(parts)


def figure(runs,kind):
    title,subtitle,xlabel,note1,note2 = INFO[kind]
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="750" viewBox="0 0 1240 750" font-family="Helvetica,Arial,sans-serif"><title>{escape(title)}</title>',
       '<rect width="1240" height="750" fill="white"/>',text(32,32,'LOOPED TRANSFORMERS   /   T = 25',14,MUTED,weight=600),
       text(32,72,title,33,weight=700),text(32,103,subtitle,18,MUTED)]
    for i,(seed,color,dash) in enumerate(STYLES):
        x=840+122*i;s.extend([line(x,98,x+30,98,color,2.6,dash),text(x+37,103,f'Seed {seed}',15)])
    for i,n in enumerate((3,5)):
        for j,arm in enumerate(ARMS):
            s.append(f'<g transform="translate({32+398*j},{130+254*i})">{panel(runs,kind,n,arm)}</g>')
    s.extend([text(620,652,xlabel,17,anchor='middle',weight=600),line(32,674,1208,674,BORDER),text(32,702,note1,15,MUTED),text(32,728,note2,15,MUTED),'</svg>'])
    return '\n'.join(s)

if __name__ == '__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else RESULTS/'t25-curves';folder.mkdir(exist_ok=True,parents=True)
    runs=load()
    for kind in INFO:
        (folder/f'{kind}.svg').write_text(figure(runs,kind)+'\n')
    print(f'Plotted {len(runs)} runs in {folder}')
