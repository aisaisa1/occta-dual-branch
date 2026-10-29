"""CPU-only consistency check of persisted executions; no fitting or GPU use."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from shared import HERE, panel_items, summarize


def main():
    panel, items = panel_items()
    panel_hash = hashlib.sha256((HERE/'panel.json').read_bytes()).hexdigest()
    checks = []
    for method in ('ananc', 'ofcl'):
        run = json.loads((HERE/(method+'_main')/'execution.json').read_text())
        output = np.load(HERE/(method+'_main')/'predictions.npz')
        assert run['details']['panel_sha256'] == panel_hash
        assert run['details']['frozen_backbone_pass']
        for path, expected in run['details']['source_hashes'].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
        eval_items = items if method == 'ananc' else [r for r in items if not r['group'].endswith('support')]
        if method == 'ofcl':
            assert run['details']['feature_rows'] == [r['path'] for r in eval_items]
            assert run['details']['old_head_rows_unchanged']
        with open(HERE/(method+'_results.csv'), encoding='utf-8') as f:
            table = list(csv.DictReader(f))
        assert len(table) == len(run['rows'])
        for row, csvrow in zip(run['rows'], table):
            state = row['state']
            if method == 'ananc':
                metrics = summarize(eval_items, output[state+'_pred'], output[state+'_score'])
            elif row['rule'] == 'head':
                metrics = summarize(eval_items, output[state+'_head'])
            else:
                metrics = summarize(eval_items, output[state+'_mob'], output[state+'_score'],
                                    0. if row['rule'] == 'MOB_native' else None)
            for k, v in metrics.items():
                if isinstance(v, (float, int)):
                    assert np.isclose(row[k], v, atol=1e-12, rtol=0), (method, state, k)
                    assert np.isclose(float(csvrow[k]), v, atol=1e-12, rtol=0)
                else:
                    assert row[k] == v
            checks.append(f'{method}/{state}/{row.get("rule", "analytic")}: stored predictions match CSV')
    comparison = list(csv.DictReader(open(HERE/'comparison_table.csv', encoding='utf-8')))
    assert len(comparison) == 12
    for row in comparison:
        if row['h_acc_auroc'] != 'N/A':
            a, b = float(row['shifted_accuracy']), float(row['auroc_s_u'])
            assert np.isclose(float(row['h_acc_auroc']), 2*a*b/(a+b))
        if row['state'] == 'after':
            before = next(r for r in comparison if r['method'] == row['method']
                          and r['rule'] == row['rule'] and r['state'] == 'before')
            for metric, key in [('clean_accuracy', 'clean_forgetting'),
                                ('shifted_accuracy', 'shifted_forgetting')]:
                assert np.isclose(float(row[key]), float(before[metric])-float(row[metric]))
    checks.append('12 comparison rows: H-score definitions and forgetting arithmetic PASS')
    for name in ('protocol.md', 'ananc_results.csv', 'ofcl_results.csv', 'comparison_table.csv',
                 'failure_analysis.md', 'final_comparison.md'):
        assert (HERE/name).stat().st_size > 0
    checks.append('all six requested deliverables nonempty; original source hashes unchanged')
    out = HERE/'verification.json'
    assert not out.exists()
    out.write_text(json.dumps(dict(status='PASS', checks=checks, panel_sha256=panel_hash), indent=2))
    print('\n'.join(checks))


if __name__ == '__main__':
    main()
