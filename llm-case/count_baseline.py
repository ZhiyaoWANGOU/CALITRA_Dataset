"""Compare the language model's predicted link count with CALITRA's own project-EM count on the same targets.

Usage, from this directory:
    python count_baseline.py inputs/evaluation.jsonl raw/requests-responses.jsonl results/count-baseline.csv

For each project, Spearman correlations are computed between each count and three targets: the number of
reference links among the ten shortlisted candidates, the shortest best prefix of the native order within the
shortlist (as in analyze.py), and the query's total number of reference links. Undefined correlations are left empty.
"""
import csv
import json
import sys

import numpy as np
from scipy.stats import spearmanr

IDS = ['C%d' % i for i in range(1, 11)]


def main(evaluation, raw, out):
    rows = [json.loads(line) for line in open(evaluation, encoding='utf-8')]
    reply = {}
    for line in open(raw, encoding='utf-8'):
        r = json.loads(line)
        if r['event'] == 'valid' and r['variant'] == 'primary':
            reply[r['project'], r['query_id']] = json.loads(r['response'])
    per = {}
    for row in rows:
        resp = reply[row['project'], row['query_id']]
        correct = set(row['correct'])
        hits = np.cumsum([0] + [int(c in correct) for c in row['native']])
        g = row['gold_count']
        f1 = [0.0 if g + k == 0 else 2 * hits[k] / (g + k) for k in range(11)]
        best = int(np.argmax(f1))  # shortest maximizing prefix
        per.setdefault(row['project'], []).append(dict(
            llm=int(resp['expected_links_among_candidates']), em=min(int(row['native_count']), 10),
            in_top=len(correct), best=best, total=g))
    out_rows = []
    for p, items in sorted(per.items()):
        for count in ('llm', 'em'):
            for target in ('in_top', 'best', 'total'):
                x = [i[count] for i in items]; y = [i[target] for i in items]
                rho = spearmanr(x, y)[0] if len(set(x)) > 1 and len(set(y)) > 1 else float('nan')
                out_rows.append(dict(project=p, count=count, target=target, rho=rho))
    for count in ('llm', 'em'):
        for target in ('in_top', 'best', 'total'):
            v = [r['rho'] for r in out_rows if r['count'] == count and r['target'] == target and r['project'] != 'median' and not np.isnan(r['rho'])]
            out_rows.append(dict(project='median', count=count, target=target, rho=float(np.median(v))))
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['project', 'count', 'target', 'rho']); w.writeheader(); w.writerows(out_rows)


if __name__ == '__main__':
    main(*sys.argv[1:4])
