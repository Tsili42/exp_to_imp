"""Compare strict direct-answer scores for the 4/10/25-pass tied counter sweep.

python -m looped.compare_ood_depth FINAL_4 FINAL_10 FINAL_25 OUTPUT_DIR
Inputs are final.csv files produced by looped.report_ood (including `loops`).
"""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import mean

DEPTHS = (4, 10, 25)
COUNTERS = (3, 5)
ARMS = ('uniform', 'broad')
SEEDS = (42, 43, 44)
LAWS = ('uniform', '0.2', '0.4', '0.6', '0.8')
HIGHLIGHT = ('uniform', '0.2', '0.8')
GRID = tuple(itertools.product(COUNTERS, ARMS, SEEDS, LAWS))
RATES = ('paper_acc', 'strict_acc', 'first_acc', 'eos_rate')
HITS = ('paper_hits', 'strict_hits', 'first_hits', 'eos_hits')
FIELDS = ('loops', 'n', 'arm', 'seed', 'law', 'total', *RATES, *HITS, 'mean_emitted_length')


def read_depth(path, expected):
    data = {}
    with path.open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or set(FIELDS) - set(header):
            raise ValueError(f'{path}: duplicate or missing final.csv columns; need {FIELDS}')
        for source in reader:
            try:
                row = {k: source[k] for k in FIELDS}
                for k in ('loops', 'n', 'seed', 'total', *HITS):
                    row[k] = int(row[k])
                for k in (*RATES, 'mean_emitted_length'):
                    row[k] = float(row[k])
                key = tuple(row[k] for k in ('n', 'arm', 'seed', 'law'))
                if row['loops'] != expected or key not in GRID or key in data:
                    raise ValueError(f'unexpected depth or duplicate/unexpected cell: {row["loops"]} {key}')
                total = row['total']
                if total <= 0 or not 1 <= row['mean_emitted_length'] <= 251:
                    raise ValueError('invalid number of examples or decoded length')
                for rate, count in zip(RATES, HITS):
                    if not (0 <= row[count] <= total and math.isclose(row[rate], row[count]/total, abs_tol=1e-12, rel_tol=1e-12)):
                        raise ValueError(f'inconsistent {rate}/{count}')
                if row['strict_hits'] > min(row['paper_hits'], row['first_hits'], row['eos_hits']):
                    raise ValueError('strict hit not accounted for in other metrics')
                data[key] = row
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{reader.line_num}: {exc}') from exc
    if len(data) != len(GRID):
        raise ValueError(f'{path}: expected 60 unique cells, missing {sorted(set(GRID)-data.keys())}')
    return data


def table(header, rows):
    return '\n'.join('| '+' | '.join(map(str, r))+' |' for r in [header, ['---']*len(header), *rows])


def plot(out, data):
    # Equally spaced categorical x positions: no interpolation to untested depths.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="976" height="700" viewBox="0 0 976 700">',
           '<title>Strict direct-answer accuracy at 4, 10, and 25 passes, by counter, training arm and test law</title>',
           '<rect width="100%" height="100%" fill="white"/><g font-family="system-ui,sans-serif" fill="#25394a">']
    def text(x,y,label,size=12,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}">{label}</text>')
    colors = ('#154c74', '#008169', '#c45122')
    text(22,30,'How does direct answering change with the number of tied passes?',22)
    text(22,55,'Each mark is one seed. Vertical: strict accuracy (%). Horizontal: pass count (categorical).',14)
    for j,s in enumerate(SEEDS):
        x = 22 + 130*j
        svg.append(f'<circle cx="{x+4}" cy="77" r="4" fill="{colors[j]}"/>')
        text(x+14,81,f'Seed {s}',14)
    for i,(n,arm) in enumerate(itertools.product(COUNTERS,ARMS)):
        for j,law in enumerate(HIGHLIGHT):
            x,y,w,h = 48+322*j,124+147*i,243,92
            text(x,y-9,f'C{n} · {arm} training · '+('uniform test' if law=='uniform' else f'test p={law}'),15)
            for t in (0,50,100):
                yt=y+(1-t/100)*h
                svg.append(f'<path d="M{x} {yt:.1f}h{w}" stroke="#dae2e7"/>')
                text(x-7,yt+4,t,11,'end')
            for k,depth in enumerate(DEPTHS):
                text(x+9+(w-18)*k/2,y+h+17,depth,12,'middle')
            for si,s in enumerate(SEEDS):
                pts=[]
                for k,d in enumerate(DEPTHS):
                    px=x+9+(w-18)*k/2+4*(si-1)
                    py=y+h*(1-data[d][n,arm,s,law]['strict_acc'])
                    pts.append((px,py))
                coords=' '.join(f'{px:.2f},{py:.2f}' for px,py in pts)
                svg.append(f'<polyline points="{coords}" fill="none" stroke="{colors[si]}" stroke-width="1.6" opacity=".8"/>')
                for px,py in pts:
                    svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{colors[si]}"/>')
    svg.append('</g></svg>')
    (out/'depth-by-seed.svg').write_text('\n'.join(svg)+'\n',encoding='utf8')


def generate(paths,out):
    data={d:read_depth(path,d) for d,path in zip(DEPTHS,paths)}
    totals={r['total'] for cells in data.values() for r in cells.values()}
    if len(totals)!=1:
        raise ValueError('final evaluation denominators differ within or across depths')
    out.mkdir(exist_ok=True,parents=True)
    delta='strict_delta_vs_4_pp'
    for d,key in itertools.product(DEPTHS,GRID):
        r=data[d][key]
        r[delta]=100*(r['strict_hits']-data[4][key]['strict_hits'])/r['total']
        # Integer form of strict > 95%, so a rounded display never changes a classification.
        r['strict_gt95']=int(100*r['strict_hits']>95*r['total'])
    with (out/'combined.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f, [*FIELDS,delta,'strict_gt95'],lineterminator='\n')
        writer.writeheader()
        writer.writerows(data[d][key] for d in DEPTHS for key in GRID)
    plot(out,data)
    doc=['# More passes through one tied block: C3 and C5 at length 25',
         f'All 36 models are included: two counters × two training arms × three matched seeds × three depths. Each model faces {totals.pop():,} fresh test sequences per law, with common test draws across arms and depths. **Strict accuracy** requires the first two generated tokens to be q₂₅ and EOS. Broader training draws 80% uniform sequences and 10% each from Binomial(n−1, .35) and Binomial(n−1, .65), in expectation. The test probabilities are held out.',
         '## What changes relative to four passes?']
    for arm in ARMS:
        clean=[]
        edges=[]
        for d in DEPTHS[1:]:
            clean.append(mean(data[d][n,arm,s,'uniform'][delta] for n in COUNTERS for s in SEEDS))
            edges.append(mean(data[d][n,arm,s,l][delta] for n in COUNTERS for s in SEEDS for l in ('0.2','0.8')))
        doc.append(f'**{arm.capitalize()} training:** 10 and 25 passes changed clean accuracy by **{clean[0]:+.1f} / {clean[1]:+.1f} points**, respectively, versus four. On the two extreme biases the changes were **{edges[0]:+.1f} / {edges[1]:+.1f} points**. These are unfiltered equal-weight means across counter/seed pairs (and both bias directions for the latter), not success rates.')
    doc.append('![Strict accuracy of all seeds at each tested depth](depth-by-seed.svg)')
    doc.extend(['## Seed means and counts answer different questions',
                'Each law column is **mean strict accuracy (%) · number of seeds strictly above 95% out of 3**. Both directions counts seeds passing on p=.2 **and** p=.8 individually, not on their average. Do not discard seeds that failed on uniform examples.'])
    rows=[]
    for n,arm,d in itertools.product(COUNTERS, ARMS, DEPTHS):
        vals=[]
        for law in HIGHLIGHT:
            group=[data[d][n,arm,s,law] for s in SEEDS]
            vals.append(f'{100*mean(r["strict_acc"] for r in group):.2f} · {sum(r["strict_gt95"] for r in group)}/3')
        both=sum(all(data[d][n,arm,s,l]['strict_gt95'] for l in ('0.2','0.8')) for s in SEEDS)
        rows.append([f'C{n}',arm,d,*vals,f'{both}/3'])
    doc.append(table(['Counter','Training','Passes','Uniform test','p=.2 test','p=.8 test','Both directions'],rows))
    doc.extend(['## Matched changes by training seed',
                'Each cell is **10 minus 4 / 25 minus 4** in percentage points, using the same counter, training distribution, seed, and test law. A positive value means the deeper model scored higher. The [combined CSV](combined.csv) includes all 180 cells, including p=.4 and .6, exact counts, strict and paper accuracies, and the matched contrasts.'])
    rows=[]
    for n,arm,s in itertools.product(COUNTERS, ARMS, SEEDS):
        vals=[' / '.join(f'{data[d][n,arm,s,l][delta]:+.2f}' for d in DEPTHS[1:]) for l in HIGHLIGHT]
        rows.append([f'C{n}',arm,s,*vals])
    doc.append(table(['Counter','Training','Seed','Uniform Δ','p=.2 Δ','p=.8 Δ'],rows))
    doc.extend(['## Scope and reproduction',
                'Within each counter these models reuse the same single block, so increasing the pass count does **not** increase trainable parameters. It **does** increase block evaluations per update and per decoded token. Residual output projections also start at different scales: initialization SD is `0.02 / sqrt(2 × passes)`. This is an equal-update comparison of the depth configurations, not an equal-compute comparison or an isolated estimate of iteration count with initialization held fixed. Three seeds per counter are descriptive evidence, not a precise success probability.',
                'From the repository root: `python -m looped.compare_ood_depth FINAL_4 FINAL_10 FINAL_25 OUTPUT_DIR`. Pass the three per-depth `final.csv` paths in that order; depth labels and the entire matched grid are checked before writing outputs.'])
    (out/'README.md').write_text('\n\n'.join(doc)+'\n',encoding='utf8')
    print(f'Validated 180 cells; wrote combined.csv, README.md and depth-by-seed.svg to {out}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('final_4','final_10','final_25','output_dir'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    generate((args.final_4,args.final_10,args.final_25),args.output_dir)
