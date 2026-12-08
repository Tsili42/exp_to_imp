"""Accuracy curves of the six uniform-trained 10-pass T=25 counters; no new inference.
Run: python looped/plot_uniform10.py [output dir]. Optional --html PATH for a responsive standalone preview.
"""
import argparse
import csv
import json
from pathlib import Path
from plot_t25 import STYLES, INK, MUTED, GRID, BORDER, line, text

ROOT = Path(__file__).resolve().parent / 'results' / 'ood-breadth-t25-10'
LAW = {'id':'Uniform test inputs', 'ood':'Shifted test inputs (p = 0.8)'}


def read_points():
    data={}
    for n in (3,5):
        for s,_,_ in STYLES:
            run=f'C{n}-T25-tied10-left-s{s}-uniform'
            with (ROOT/(run+'.jsonl')).open() as f: rows=[json.loads(l) for l in f]
            cfg=rows[0]['config']; assert (cfg['n'],cfg['T'],cfg['loops'],cfg['layers_per_loop'],cfg['arch'],cfg['curriculum'],cfg['train_distribution'],cfg['seed'])==(n,25,10,1,'tied','left','uniform',s)
            probes=[r for r in rows if r['event']=='probe'];assert [r['stage'] for r in probes]==list(range(1,26))
            for law in LAW:
                for r in probes:
                    k=r['stage'];q=r[law];N=sum(q['n_by_raw_sum']);hits=sum(q['correct_by_raw_sum'])
                    assert r['step']==k*2000 and q['prefix']==k and N==1024 and hits/N==q['acc']
                    data[n,s,k,law]=(r['step'],hits,N,q['acc'])
    return data


def panel(d,n,law):
    left,right,top,bottom=48,469,45,224
    x=lambda k:left+(k-1)/24*(right-left)
    y=lambda pct:bottom-(bottom-top)*(pct+2)/104
    out=[text(2,26,f'C{n}  ·  {LAW[law]}',21,weight=600)]
    for pct in (0,25,50,75,100):
        out.extend([line(left,y(pct),right,y(pct),GRID),text(left-8,y(pct)+4,pct,14,MUTED,'end')])
    for k in (1,5,10,15,20,25):
        if k not in (1,25):out.append(line(x(k),top,x(k),bottom,'#edf1f4'))
        out.extend([line(x(k),bottom,x(k),bottom+4,BORDER),text(x(k),bottom+20,k,15,MUTED,'middle')])
    out.extend([line(left,top,left,bottom,BORDER),line(left,bottom,right,bottom,BORDER),line(left,y(100/n),right,y(100/n),'#697988',1.2,'4 4')])
    for s,color,dash in STYLES:
        pts=' '.join(f'{x(k):.2f},{y(100*d[n,s,k,law][3]):.2f}' for k in range(1,26))
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash or "none"}" points="{pts}"><title>Seed {s}</title></polyline>')
    return ''.join(out)


def legend():
    a=[]
    for j,(s,col,dash) in enumerate(STYLES):
        x=30+j*117;a.extend([line(x,110,x+29,110,col,2.8,dash),text(x+35,115,f'Seed {s}',15)])
    a.extend([line(404,110,433,110,'#697988',1.2,'4 4'),text(440,115,'Chance (1/n)',15,MUTED)]);return ''.join(a)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path,nargs='?',default=ROOT/'uniform-training-curves');p.add_argument('--html',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True); d=read_points()
    with (a.out/'points.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['counter','seed','stage','test_inputs','update','correct','n','accuracy']);w.writerows([('C'+str(n),s,k,law,*point) for (n,s,k,law),point in d.items()])
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="735" viewBox="0 0 1040 735" font-family="Helvetica,Arial,sans-serif"><title>Accuracy across training stages: T=25, one block repeated 10 times, uniform training only</title><rect width="100%" height="100%" fill="white"/>',text(30,31,'UNIFORM TRAINING   /   T = 25   /   LEFT REMOVAL',14,MUTED,weight=600),text(30,72,'First-state accuracy with one block repeated 10 times',32,weight=700),legend()]
    ps=[]
    for i,n in enumerate((3,5)):
        for j,law in enumerate(LAW):
            v=panel(d,n,law);parts.append(f'<g transform="translate({30+503*j},{135+256*i})">{v}</g>');ps.append(f'<svg role="img" aria-label="C{n} {LAW[law]}" viewBox="-1 0 486 250" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif">{v}</svg>')
    parts.extend([text(520,666,'Curriculum stage (2,000 optimizer updates per stage)',17,anchor='middle',weight=600),line(30,684,1010,684,BORDER),text(30,708,'Y: percent correct on the first required state, on 1,024 fresh sequences per point. At stage k the target is the state after k inputs.',14,MUTED),text(30,728,'Only stage 25 probes the final state directly. The separate 4,096-sequence final-answer + EOS test is not plotted.',14,MUTED),'</svg>'])
    (a.out/'accuracy.svg').write_text('\n'.join(parts)+'\n')
    if a.html:
        colors=' '.join(f'<span><svg viewBox="0 0 30 10" width="30" height="10">{line(1,5,29,5,c,2.5,ds)}</svg> Seed {s}</span>' for s,c,ds in STYLES)
        a.html.write_text('''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>T=25 accuracy · 10 tied passes · uniform training</title><style>:root{--host-bg:var(--background);--bg:var(--host-bg,#fff);--ink:var(--foreground,#203348)}*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);font:max(14px,var(--font-size,15px))/1.45 var(--font-sans,system-ui,sans-serif);padding:clamp(24px,4vw,46px);margin:0}main{max-width:1150px;margin:auto}h1{font-size:1.5em;line-height:1.2;margin:0 0 .4em}p{margin:.35em 0 .6em;max-width:82ch}.legend{display:flex;flex-wrap:wrap;gap:.45em 1.1em;margin:.9em 0}.grid{background:#fff;border-radius:5px;padding:8px;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.grid svg{display:block;width:100%}@media(max-width:790px){.grid{grid-template-columns:repeat(1,minmax(0,1fr));max-width:560px}}@media(min-width:630px) and (max-width:790px){.grid{grid-template-columns:repeat(2,minmax(0,1fr));max-width:none}.grid svg text[text-anchor="middle"],.grid svg text[text-anchor="end"]{font-size:19px}}</style><main><h1>Accuracy across training: one block × 10, T=25</h1><p>Uniform training only, left-removal curriculum. Each line is a seed; grey dashed lines mark chance. The p=0.8 panels change the test inputs, not the training inputs.</p><div class="legend">'''+colors+'</div><div class="grid">'+''.join(ps)+'''</div><p><b>Horizontal:</b> curriculum stage (2,000 updates per stage). <b>Vertical:</b> first-state accuracy (%), evaluated on 1,024 fresh sequences. At stage <i>k</i> the first required output is the state after <i>k</i> inputs. Only at stage 25 is that the final state.</p></main>''')

if __name__=='__main__':main()
