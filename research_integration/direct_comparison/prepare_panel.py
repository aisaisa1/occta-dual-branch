"""Prepare identity-only panel from existing manifests/caches. No image scoring."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RI = HERE.parent


def main():
    out = HERE / 'panel.json'
    assert not out.exists(), 'Refusing to overwrite panel'
    old = json.loads((RI / 'manifests/old_classes.json').read_text())
    novel = json.loads((RI / 'manifests/novel_classes.json').read_text())
    with open(RI / 'manifests/k_pool.csv', encoding='utf-8') as f:
        k = list(csv.DictReader(f))
    wnids = sorted({r['label'] for r in k})
    global_ids = [wnids.index(w) for w in old['classes']]
    mapping = {c: i for i, c in enumerate(global_ids)}
    panel = {'seed': 1, 'corruption': 'gaussian_noise', 'severity': 5,
             'old_global_ids': global_ids, 'old_classes': old['classes'],
             'novel_classes': novel['classes'], 'items': []}

    def add(path, label, group, index=-1):
        assert Path(path).is_file(), path
        panel['items'].append(dict(path=str(path), label=int(label), group=group,
                                   stream_index=int(index)))

    for i, w in enumerate(old['classes']):
        assert len(old['supports'][w]) == 5
        for p in old['supports'][w]:
            add(p, i, 'old_support')
        clean = [r for r in k if r['label'] == w and r['split'] == 'k_cal']
        assert len(clean) == 1
        add(clean[0]['path'], i, 'clean_known')
    pb = np.load(RI / 'cache/panelB_features.npz')
    for i, c in enumerate(novel['classes']):
        for p in novel['supports'][c]:
            add(p, 100+i, 'novel_support')
        paths = sorted(pb['paths'][(pb['groups'] == 'novel_test') & (pb['labels'] == i)])
        for p in paths[:10]:
            add(str(p), 100+i, 'novel_eval')
    stream = np.load(RI / 'cache/gateD_stream_cache.npz')
    y = stream['labels']
    cal = np.arange(len(y)) % 5 == 0
    for group, inds in [('shifted_known', np.flatnonzero(np.isin(y, global_ids) & ~cal)),
                        ('u_cal', np.flatnonzero((y == -1) & cal)),
                        ('u_eval', np.flatnonzero((y == -1) & ~cal)[:512])]:
        for i in inds:
            add(str(stream['paths'][i]), mapping.get(int(y[i]), -1), group, i)
    identity = lambda p: (Path(p).parent.name, Path(p).name)
    support = {identity(x['path']) for x in panel['items'] if x['group'].endswith('support')}
    evaluation = {identity(x['path']) for x in panel['items'] if x['group'] in
                  ('novel_eval', 'clean_known', 'shifted_known')}
    assert not support & evaluation, 'Support/evaluation identity overlap'
    uc = {x['path'] for x in panel['items'] if x['group'] == 'u_cal'}
    ue = {x['path'] for x in panel['items'] if x['group'] == 'u_eval'}
    assert not uc & ue
    counts = {g: sum(x['group'] == g for x in panel['items']) for g in
              sorted({x['group'] for x in panel['items']})}
    assert counts == dict(clean_known=100, novel_eval=100, novel_support=50,
                          old_support=500, shifted_known=407, u_cal=998, u_eval=512), counts
    out.write_text(json.dumps(panel, indent=2), encoding='utf-8')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
