"""Run original AnaNC or OFCL mechanisms on the locked DOCO-data panel."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from shared import HERE, panel_items, summarize, write_csv


class Images(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row = self.items[i]
        with Image.open(row['path']) as im:
            x = self.transform(im.convert('RGB'))
        return x, row['label']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_hash(model, exclude_head=False):
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        if exclude_head and (name.startswith('head.') or name.startswith('prompt.')):
            continue
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def loader(items, transform, shuffle=False, batch=25):
    return DataLoader(Images(items, transform), batch_size=batch, shuffle=shuffle,
                      num_workers=0, generator=torch.Generator().manual_seed(1))


def ananc_run(items, smoke, artifacts):
    repo = Path(r'C:\Users\s2\cl try\ANANC\AnaNC')
    os.environ['HF_HOME'] = str(Path.home()/'.cache/huggingface')
    os.environ['HF_HUB_CACHE'] = str(Path.home()/'.cache/huggingface/hub')
    sys.path.insert(0, str(repo))
    from backbone import Backbone, get_processor
    from models.ananc import AnaNC
    from types import SimpleNamespace
    sources = [repo/'models/ananc.py', repo/'backbone.py']
    hashes = {str(p): digest(p) for p in sources}
    backbone = Backbone(SimpleNamespace(backbone='dino', device='cuda'))
    backbone.model.eval()
    before = model_hash(backbone.model)
    t = time.perf_counter()
    features = []
    with torch.no_grad():
        for x, _ in loader(items, get_processor('dino'), batch=32):
            features.append(backbone.forward(x).cpu().numpy())
    torch.cuda.synchronize()
    feature_s = time.perf_counter()-t
    x = np.concatenate(features).astype(np.float32)
    assert model_hash(backbone.model) == before
    del backbone
    torch.cuda.empty_cache()
    group = np.array([r['group'] for r in items])
    y = np.array([r['label'] for r in items])
    learner = AnaNC(D=5000, reg=100., seed=1, device=torch.device('cuda'))
    rows, saved = [], {}
    for state, support_group in [('before', 'old_support'), ('after', 'novel_support')]:
        t = time.perf_counter()
        fit = group == support_group
        learner.update(x[fit], y[fit])
        torch.cuda.synchronize()
        fit_s = time.perf_counter()-t
        assert learner.num_classes == (100 if state == 'before' else 110)
        t = time.perf_counter()
        pred = learner.predict(x, batch_size=32)
        score = learner.score(x, batch_size=32)
        torch.cuda.synchronize()
        score_s = time.perf_counter()-t
        assert set(pred).issubset(set(range(learner.num_classes)))
        saved[state+'_pred'] = pred
        saved[state+'_score'] = score
        row = summarize(items, pred, score)
        row.update(method='AnaNC', implementation='original update/predict/score; native DINO',
                   state=state, output_classes=learner.num_classes, fit_s=fit_s,
                   score_s=score_s, feature_extraction_s=feature_s,
                   D=5000, regularization=100, classifier_updates=learner.num_updates)
        rows.append(row)
    assert hashes == {str(p): digest(p) for p in sources}
    np.savez_compressed(artifacts/'predictions.npz', **saved)
    return rows, dict(source_hashes=hashes, frozen_backbone_pass=True)


def ofcl_run(items, smoke, artifacts):
    repo = Path(r'C:\Users\s2\cl try\OFCL\OFCL')
    sys.path.insert(0, str(repo))
    import configs
    import engine_open as engine
    from vit import VisionTransformer
    from dataloader import build_transform
    from timm.optim import create_optimizer
    sources = [repo/p for p in ['engine_open.py', 'vit.py', 'prompt.py', 'configs.py', 'dataloader.py']]
    hashes = {str(p): digest(p) for p in sources}
    ap = argparse.ArgumentParser()
    configs.get_args_parser(ap)
    args = ap.parse_args([])
    args.n_classes, args.base_ways, args.ways, args.n_tasks = 110, 100, 10, 2
    args.base_epochs, args.epochs = (1, 2) if smoke else (5, 20)
    args.output_dir, args.seed, args.print_freq = '', 1, 1000
    args.dataset = 'DOCO_ImageNet100_NINCO10_verified'
    original = VisionTransformer(num_classes=110).cuda()
    original.load_pretrained(str(repo/'ViT-B_16.npz'))
    original.eval()
    for p in original.parameters():
        p.requires_grad_(False)
    model = VisionTransformer(num_classes=110, prompt_length=args.prompt_length,
          embedding_key=args.embedding_key, prompt_init=args.prompt_key_init,
          prompt_pool=args.prompt_pool, prompt_key=args.prompt_key,
          pool_size=args.pool_size, top_k=args.top_k,
          batchwise_prompt=args.batchwise_prompt, prompt_key_init=args.prompt_key_init,
          head_type=args.head_type, use_prompt_mask=args.use_prompt_mask,
          ways=10, num_tasks=2).cuda()
    model.load_pretrained(str(repo/'ViT-B_16.npz'))
    for n, p in model.named_parameters():
        if n.startswith(tuple(args.freeze)):
            p.requires_grad_(False)
    fixed_before = model_hash(model, exclude_head=True)
    class_mask = [list(range(100)), list(range(100,110))]
    train_tf, eval_tf = build_transform(True, args), build_transform(False, args)
    eval_items = [r for r in items if not r['group'].endswith('support')]
    eval_loader = loader(eval_items, eval_tf, batch=32)
    engine.anchor_dict, engine.R_dict = {}, {}
    rows, saved = [], {}
    old_head_before = None
    for tid, state, train_group, epochs in [(0, 'before', 'old_support', args.base_epochs),
                                           (1, 'after', 'novel_support', args.epochs)]:
        for n, p in model.named_parameters():
            if n.startswith('prompt.'):
                p.requires_grad_(n in (f'prompt.prompt_{tid}', f'prompt.prompt_key_{tid}'))
        optimizer = create_optimizer(args, model)
        support = [r for r in items if r['group'] == train_group]
        train_loader = loader(support, train_tf, shuffle=True, batch=args.batch_size)
        t = time.perf_counter()
        for epoch in range(epochs):
            engine.train_one_epoch(model, original, torch.nn.CrossEntropyLoss(),
                    train_loader, optimizer, torch.device('cuda'), epoch,
                    max_norm=args.clip_grad, task_id=tid, class_mask=class_mask, args=args)
        torch.cuda.synchronize()
        fit_s = time.perf_counter()-t
        assert model_hash(model, exclude_head=True) == fixed_before, 'Backbone changed'
        active = 100 if tid == 0 else 110
        assert set(engine.anchor_dict) == set(range(active))
        assert all(np.isfinite(v) for v in engine.R_dict.values())
        if tid == 0:
            old_head_before = (model.head.weight[:100].detach().clone(), model.head.bias[:100].detach().clone())
        else:
            assert torch.equal(old_head_before[0], model.head.weight[:100])
            assert torch.equal(old_head_before[1], model.head.bias[:100])
        model.eval()
        t = time.perf_counter()
        head, mob, score, open_flags = [], [], [], []
        with torch.no_grad():
            for images, _ in eval_loader:
                images = images.cuda()
                original_out = original(images)
                out = model(images, task_id=tid, cls_features=original_out['pre_logits'], train=False)
                assert torch.isfinite(out['logits']).all()
                head.append(out['logits'][:, :active].argmax(1).cpu().numpy())
                pred, flags = engine.open_classfier(out['pre_logits'])
                ids = list(engine.anchor_dict)
                d = torch.cdist(out['pre_logits'], torch.stack([engine.anchor_dict[c] for c in ids]))
                mind, idx = d.min(1)
                radii = torch.tensor([engine.R_dict[c] for c in ids], device='cuda')
                s = (radii[idx]-mind).cpu().numpy()
                assert np.array_equal(flags.numpy() == 1, s > 0)
                mob.append(pred.numpy()); score.append(s); open_flags.append(flags.numpy())
        torch.cuda.synchronize()
        score_s = time.perf_counter()-t
        head, mob, score = np.concatenate(head), np.concatenate(mob), np.concatenate(score)
        saved[state+'_head'] = head; saved[state+'_mob'] = mob; saved[state+'_score'] = score
        for rule, pred, threshold in [('head', head, None), ('MOB_native', mob, 0.), ('MOB_Ucal', mob, None)]:
            row = summarize(eval_items, pred, None if rule == 'head' else score, threshold)
            row.update(method='OFCL', implementation='original model/train_one_epoch/open_classfier',
                       rule=rule, state=state, output_classes=active, epochs=epochs,
                       fit_s=fit_s, score_s=score_s, backbone='OFCL Google ViT-B_16.npz',
                       head_type=args.head_type)
            rows.append(row)
        print('STAGE', state, 'native training/evaluation and frozen-backbone checks PASS', flush=True)
    assert hashes == {str(p): digest(p) for p in sources}
    np.savez_compressed(artifacts/'predictions.npz', **saved)
    return rows, dict(source_hashes=hashes, frozen_backbone_pass=True,
                     old_head_rows_unchanged=True, config=vars(args),
                     feature_rows=[r['path'] for r in eval_items])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['ananc', 'ofcl'], required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--run-tag', default='')
    cli = ap.parse_args()
    out = HERE / (cli.method + ('_smoke' if cli.smoke else '_main') + cli.run_tag)
    assert not out.exists(), f'Refusing overwrite {out}'
    out.mkdir()
    panel, items = panel_items(cli.smoke)
    torch.manual_seed(1); np.random.seed(1); random.seed(1)
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    rows, details = (ananc_run if cli.method == 'ananc' else ofcl_run)(items, cli.smoke, out)
    total = time.perf_counter()-t
    import ctypes
    from ctypes import wintypes
    class ProcessMemory(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ('PeakWorkingSetSize', 'WorkingSetSize',
             'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    mi = ProcessMemory()
    mi.cb = ctypes.sizeof(mi)
    get_handle = ctypes.windll.kernel32.GetCurrentProcess
    get_handle.restype = wintypes.HANDLE
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    assert get_memory(get_handle(), ctypes.byref(mi), mi.cb)
    memory = dict(gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  host_peak_working_set_mib=mi.PeakWorkingSetSize/2**20)
    for row in rows:
        row.update(memory); row['run_wall_s'] = total
        row['scope'] = 'smoke' if cli.smoke else 'small_shared_development'
        row['stream_seed'] = 1
    details.update(wall_s=total, **memory, torch_version=torch.__version__,
                   python=sys.executable, panel_sha256=digest(HERE/'panel.json'))
    (out/'execution.json').write_text(json.dumps(dict(rows=rows, details=details), indent=2))
    if not cli.smoke:
        write_csv(HERE/(cli.method+'_results.csv'), rows)
    print(json.dumps(dict(rows=rows, resources=memory, wall_s=total), indent=2), flush=True)


if __name__ == '__main__':
    main()
