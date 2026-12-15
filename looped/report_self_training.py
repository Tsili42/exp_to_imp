"""Summarize paired self-training and archived ordinary-left U4 metrics, per counter."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, stdev


RESULTS = Path(__file__).resolve().parent / 'results'
LAWS = ['uniform', '0.8', '0.2', '0.4', '0.6']


def export(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path, n, T, seed, self_train):
    with gzip.open(path, 'rt') as f:
        events = [json.loads(line) for line in f]
    a = events[0]['config']
    assert (a['n'], a['T'], a['seed']) == (n, T, seed)
    assert a['arch'] == 'untied' and a['loops'] == events[0]['unique_blocks'] == 4
    assert a['curriculum'] == 'left' and a.get('self_train', False) == self_train
    assert a['steps'] == 50000 and a['batch_size'] == 128 and a['train_distribution'] == 'uniform'
    assert a['dropout'] == .1 and a['nextlat_h'] == a['nextlat_kl'] == a.get('attention_entropy', 0) == 0
    assert (a['stage_eval'], a['eval_examples']) == (1024, 4096)
    assert events[-1]['event'] == 'final' and events[-2]['event'] == 'bias_sweep'
    return events


def transitions(previous, current):
    # Always normalize by ALL prompts, not only those already misclassified.
    assert len(previous) == len(current) == 1024
    pairs = list(zip(previous, current))
    rates = dict(new_error=mean(a == 0 and b != 0 for a, b in pairs),
                 repaired=mean(a != 0 and b == 0 for a, b in pairs),
                 same_wrong_state=mean(a == b and a > 0 for a, b in pairs),
                 changed_wrong_state=mean(a > 0 and b > 0 and a != b for a, b in pairs),
                 invalid_both_wrong=mean(a != 0 and b != 0 and min(a, b) < 0 for a, b in pairs))
    assert sum(rates.values()) + mean(a == b == 0 for a, b in pairs) == 1
    return rates


def report(n, raw, controls, out):
    stages, audits, paired, final, summary = [], [], [], [], []
    for T in (15, 25):
        for seed in range(42, 52):
            tag = f'C{n}-T{T}-L4-s{seed}'
            for arm, path in [('vanilla', controls/f'{tag}-Vbase.jsonl.gz'), ('self', raw/f'{tag}.jsonl.gz')]:
                events = read(path, n, T, seed, arm == 'self')
                key = dict(counter=f'C{n}', T=T, seed=seed, arm=arm)
                ev = [r for r in events if r['event'] == 'stage_eval']
                assert [r['stage'] for r in ev] == list(range(1, T+1))
                for r in ev:
                    stages.append(dict(**key, stage=r['stage'], step=r['step'],
                                       iid=r['id']['paper_acc'], p8=r['ood']['paper_acc']))
                sweep = events[-2]['scores']
                scores = {p: sweep[p]['paper_acc'] for p in LAWS}
                train = [r for r in events if r['event']=='train' and r['step'] > 49500]
                assert [r['step'] for r in train] == list(range(49500+500//len(train),50001,500//len(train)))
                fit = dict(last500_ce=mean(r['mean_ce'] for r in train), teacher_mode='',
                           teacher_student_agreement='', previous_wrong='', same_wrong='')
                if arm == 'self':
                    final_set = next(r for r in events if r['event']=='self_labels' and r['stage']==T)
                    predicted = [0]*n
                    for total, bins in enumerate(final_set['final_offset_by_sum']):
                        for offset, count in enumerate(bins):
                            predicted[(total+offset)%n] += count
                    fit['teacher_mode'] = max(predicted)/sum(predicted)
                    left, right = [r['id'] for r in events if r['event']=='paired_offsets'][-2:]
                    fit['teacher_student_agreement'] = mean(x==y and x>=0 for x,y in zip(left,right))
                    fit['previous_wrong'] = sum(x>0 for x in left)
                    fit['same_wrong'] = sum(x==y and x>0 for x,y in zip(left,right))
                final.append(dict(**key, **scores, **fit, joint=all(scores[p] > .95 for p in LAWS[:3]),
                                  **{'strict_'+p: sweep[p]['strict_acc'] for p in LAWS}))
                if arm == 'vanilla':
                    continue
                panels = [r for r in events if r['event'] == 'paired_offsets']
                labels = [r for r in events if r['event'] == 'self_labels']
                assert len(panels) == T and len(labels) == T-1
                for k, row in enumerate(labels, 2):
                    assert row['stage'] == panels[k-1]['stage'] == k and row['teacher_stage'] == k-1
                    count = row['examples']
                    audits.append(dict(**key, stage=k, examples=count,
                                       exact_suffix=row['exact_suffix']/count,
                                       first_retained=row['correct_per_state'][0]/count,
                                       final_label=row['correct_per_state'][-1]/count,
                                       format_override=row['format_overrides']/count,
                                       missing_eos=row['missed_eos']/count,
                                       generation_seconds=row['generation_seconds']))
                    for law in ['id', 'ood']:
                        a, b = panels[k-2][law], panels[k-1][law]
                        paired.append(dict(**key, stage=k, law=('uniform' if law=='id' else '0.8'),
                                           teacher_acc=a.count(0)/len(a), student_acc=b.count(0)/len(b),
                                           **transitions(a, b)))
        for law in LAWS:
            a, b = [[r for r in final if r['arm'] == arm and r['T'] == T] for arm in ['vanilla', 'self']]
            assert [r['seed'] for r in a] == [r['seed'] for r in b] == list(range(42,52))
            x, y = [r[law] for r in a], [r[law] for r in b]
            delta = [v-u for u,v in zip(x,y)]
            summary.append(dict(counter=f'C{n}', T=T, law=law, seeds=len(x),
                                vanilla_success=sum(u>.95 for u in x), self_success=sum(v>.95 for v in y),
                                vanilla_mean=mean(x), vanilla_sd=stdev(x), self_mean=mean(y), self_sd=stdev(y),
                                paired_delta=mean(delta), paired_sd=stdev(delta)))
    for name, rows in [('summary', summary), ('final', final), ('stages', stages), ('labels', audits), ('paired', paired)]:
        export(out/f'C{n}-{name}.csv', rows)
    display = {}
    for t in (15, 25):
        g = display[t] = {'summary':[r for r in summary if r['T'] == t]}
        for arm in ('self','vanilla'):
            by_seed = [[r for r in stages if r['T']==t and r['arm']==arm and r['seed']==seed]
                       for seed in range(42,52)]
            assert all(len(rs)==t for rs in by_seed)
            g[arm] = {law:[[r[law] for r in rs] for rs in by_seed] for law in ('iid','p8')}
        g['labels'] = [mean(1-r['final_label'] for r in audits if r['T']==t and r['stage']==k)
                       for k in range(2,t+1)]
        g['pairs'] = {}
        for law in ('uniform','0.8'):
            cells = g['pairs'][law] = []
            for k in range(2,t+1):
                rs = [r for r in paired if r['T']==t and r['stage']==k and r['law']==law]
                assert len(rs) == 10
                cells.append([mean(r['new_error'] for r in rs), mean(r['repaired'] for r in rs),
                              mean(r['same_wrong_state'] for r in rs),
                              mean(r['changed_wrong_state']+r['invalid_both_wrong'] for r in rs)])
    text = Path(__file__).with_name('self_curves.html').read_text()
    text = text.replace('@@N@@', str(n)).replace('@@D@@', str(n-1))
    (out/f'C{n}-curves.html').write_text(text.replace('@@DATA@@', json.dumps(display, allow_nan=False)))
    for row in summary:
        print(f"C{n} T{row['T']} {row['law']}: {row['vanilla_success']}/10 -> {row['self_success']}/10; "
              f"{row['vanilla_mean']:.2%} -> {row['self_mean']:.2%} (SD {row['self_sd']:.2%})")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=RESULTS/'self-left')
    p.add_argument('--raw', type=Path)
    p.add_argument('--controls', type=Path, default=RESULTS/'nextlat-untied4'/'metrics')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for counter in (3,5):
        report(counter, a.raw or a.out/'metrics', a.controls, a.out)
