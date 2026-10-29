"""CPU replay of cached DOCO predictions and synthesis of executed native runs."""
import argparse
import json
import time
import numpy as np
from scipy.special import logsumexp, softmax
from shared import HERE, panel_items, summarize, write_csv


def doco(smoke):
    panel, items = panel_items(smoke)
    items = [r for r in items if r['group'] in ('shifted_known', 'u_cal', 'u_eval')]
    cache = np.load(HERE.parent/'cache/gateD_stream_cache.npz')
    indices = np.array([r['stream_index'] for r in items])
    assert list(cache['paths'][indices]) == [r['path'] for r in items]
    ids = np.array(panel['old_global_ids'])
    mapping = {int(g): i for i, g in enumerate(ids)}
    rows = []
    for universe in ('native_1000', 'restricted_100_readout'):
        t = time.perf_counter()
        logits = cache['logits'][indices].astype(float)
        if universe == 'restricted_100_readout':
            logits = logits[:, ids]
            pred = logits.argmax(1)
        else:
            pred = np.array([mapping.get(int(g), -2) for g in logits.argmax(1)])
        probability = softmax(logits, axis=1)
        scores = {'energy': logsumexp(logits, axis=1),
                  'negative_entropy': (probability*np.log(np.maximum(probability, 1e-300))).sum(1)}
        for score_name, score in scores.items():
            row = summarize(items, pred, score)
            row.update(method='DOCO', implementation=universe, rule=score_name,
                       state='before', scope='smoke' if smoke else 'small_shared_development',
                       stream_seed=1, output_classes=1000 if universe == 'native_1000' else 100,
                       cached_replay_s=time.perf_counter()-t,
                       note='cached original adaptation; no retraining; U-cal threshold is external evaluation')
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    rows = doco(args.smoke)
    suffix = '_smoke_retry' if args.smoke else '_main'
    for method in ('ananc', 'ofcl'):
        run = json.loads((HERE/(method+suffix)/'execution.json').read_text())
        assert run['details']['frozen_backbone_pass']
        rows.extend(run['rows'])
    for row in rows:
        if row['method'] != 'DOCO':
            before = next(r for r in rows if r['method'] == row['method'] and r['state'] == 'before'
                          and r.get('rule') == row.get('rule'))
            row['clean_forgetting'] = before['clean_accuracy']-row['clean_accuracy']
            row['shifted_forgetting'] = before['shifted_accuracy']-row['shifted_accuracy']
        row['comparison_group'] = ('native1000_context_only' if row['implementation'] == 'native_1000'
                                   else ('shared_100_old_pre_acquisition' if row['state'] == 'before'
                                         else 'verified_110_class_post_acquisition'))
    if args.smoke:
        out = HERE/'shared_smoke.json'
        assert not out.exists()
        out.write_text(json.dumps(rows, indent=2))
    else:
        write_csv(HERE/'comparison_table.csv', rows)
    for row in rows:
        print({k: row.get(k, 'N/A') for k in ('method', 'implementation', 'rule', 'state',
              'shifted_accuracy', 'auroc_s_u', 'h_acc_auroc', 'novel_accuracy',
              'unknown_rejection', 'shifted_acceptance', 'clean_forgetting', 'shifted_forgetting')})


if __name__ == '__main__':
    main()
