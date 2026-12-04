"""Write descriptive counts of the coded studies to summary-counts.csv."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summarize(rows):
    def cut(row):
        return row['cut_metrics'] not in {
            'none', 'precision–recall curve',
            'precision–recall curve; F-measure at recall points',
        }
    def has_rule(row):
        return row['cut_selection'] not in {'not stated', 'unclear', 'not applicable'}
    def all_rows(row):
        return True
    subjects = [
        ('ranking metrics only', lambda r: r['ranking_metrics'] != 'none' and r['cut_metrics'] == 'none', all_rows),
        ('P/R/F at a specified decision', cut, all_rows),
        ('selection basis stated for the proposed rule', has_rule, cut),
        ('explicitly reports selection on evaluation data for the proposed rule', lambda r: r['cut_selection'] == 'tuned on the evaluation data', cut),
        ('number of final proposals', lambda r: r['reports_n_proposed'] == 'yes', lambda r: r['reports_n_proposed'] in {'yes', 'no'}),
        ('distribution of final lengths', lambda r: r['reports_length_distribution'] == 'yes', lambda r: r['reports_length_distribution'] in {'yes','no'}),
        ('matched final lengths', lambda r: r['matched_length_comparison'] == 'yes', lambda r: r['matched_length_comparison'] in {'yes','no'}),
        ('multiple cutoffs or depths', lambda r: r['threshold_sensitivity'] == 'yes', lambda r: r['threshold_sensitivity'] in {'yes','no'}),
    ]
    groups = {'all': rows}
    for first,last in [(2015,2019),(2020,2023),(2024,2026)]:
        groups[f'{first}–{last}'] = [r for r in rows if first <= int(r['citation'][-4:]) <= last]
    families = {'IR': {'IR','IR; supervised ML or DL'}, 'embeddings or supervised learning': {'embeddings','IR; supervised ML or DL','supervised ML or DL','graph'}, 'LLM': {'LLM prompting or judging'}, 'hybrid (primary technique)': {'hybrid'}}
    for group,techniques in families.items():
        groups[group] = [r for r in rows if r['technique'] in techniques]
    with (HERE/'summary-counts.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['subset','indicator','numerator','denominator','subset_papers','percent'])
        for group,sample in groups.items():
            for label,measure,eligible in subjects:
                subset=[r for r in sample if eligible(r)]
                yes=sum(measure(r) for r in subset)
                w.writerow([group,label,yes,len(subset),len(sample),f'{100*yes/len(subset):.1f}' if subset else ''])


if __name__ == '__main__':
    with (HERE/'tlr-audit.csv').open() as stream:
        summarize(list(csv.DictReader(stream)))
