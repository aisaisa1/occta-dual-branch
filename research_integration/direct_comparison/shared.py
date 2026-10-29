"""Identity-preserving loaders and explicitly defined comparison metrics."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


def panel_items(smoke=False):
    panel = json.loads((HERE / 'panel.json').read_text())
    if not smoke:
        return panel, panel['items']
    seen = {}
    items = []
    for row in panel['items']:
        g = row['group']
        key = (g, row['label']) if g == 'novel_eval' else g
        limit = {'shifted_known': 32, 'u_eval': 32, 'clean_known': 20,
                 'novel_eval': 2}.get(g, 100000)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= limit:
            items.append(row)
    return panel, items


def harmonic(a, b):
    return 2*a*b/(a+b) if a+b else 0.0


def summarize(items, pred, score=None, native_threshold=None):
    g = np.array([r['group'] for r in items])
    y = np.array([r['label'] for r in items])
    correct = np.asarray(pred) == y
    masks = {k: g == k for k in ('clean_known', 'shifted_known', 'novel_eval', 'u_cal', 'u_eval')}
    s, u, n, uc = (masks[k] for k in ('shifted_known', 'u_eval', 'novel_eval', 'u_cal'))
    row = {k+'_n': int(v.sum()) for k, v in masks.items()}
    row.update(clean_accuracy=float(correct[masks['clean_known']].mean()) if masks['clean_known'].any() else None,
               shifted_accuracy=float(correct[s].mean()),
               novel_accuracy=float(correct[n].mean()) if n.any() else None)
    if score is None:
        return row
    score = np.asarray(score)
    assert np.isfinite(score).all()
    row['auroc_s_u'] = float(roc_auc_score(np.r_[np.ones(s.sum()), np.zeros(u.sum())],
                                         np.r_[score[s], score[u]]))
    row['auroc_novel_u'] = (float(roc_auc_score(np.r_[np.ones(n.sum()), np.zeros(u.sum())],
                                             np.r_[score[n], score[u]])) if n.any() else None)
    row['h_acc_auroc'] = harmonic(row['shifted_accuracy'], row['auroc_s_u'])
    if native_threshold is None:
        q = np.sort(score[uc])
        k = int(np.floor(.05*len(q)))
        threshold = float(q[len(q)-k-1])
        row['operating_rule'] = 'U-cal <=5%, strict high-score order statistic'
    else:
        threshold = float(native_threshold)
        row['operating_rule'] = 'native MOB: distance < radius'
    accept = score > threshold
    row.update(threshold=threshold, u_fa_cal=float(accept[uc].mean()),
               u_fa_eval=float(accept[u].mean()), unknown_rejection=float((~accept[u]).mean()),
               shifted_acceptance=float(accept[s].mean()), novel_acceptance=float(accept[n].mean()) if n.any() else None,
               shifted_correct_accepted=float((accept[s] & correct[s]).mean()),
               novel_correct_accepted=float((accept[n] & correct[n]).mean()) if n.any() else None,
               novel_purity=float(correct[n & accept].mean()) if (n & accept).any() else None)
    row['h_open'] = harmonic(row['shifted_correct_accepted'], row['unknown_rejection'])
    if native_threshold is None:
        assert row['u_fa_cal'] <= .05
    return row


def write_csv(path, rows):
    import csv
    assert not path.exists(), f'Refusing overwrite: {path}'
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='N/A')
        w.writeheader()
        w.writerows({k: ('N/A' if v is None else v) for k, v in row.items()} for row in rows)
