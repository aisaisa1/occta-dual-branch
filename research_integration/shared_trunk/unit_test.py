"""CPU unit tests for prompt_dino (real DINOv2-L/14 lc weights from the local hub cache; no GPU, no download).
  CUDA_VISIBLE_DEVICES=-1 <doco env python> -B -m research_integration.shared_trunk.unit_test
T1 raw path == official hub lc model logits, for every tested k (k in 0, 12, 18, 21, 24)
T2 raw packed features identical across k (bitwise)
T3 prompted path: k=24 with prompts == raw (no block after the insertion point; prompts stripped)  [sanity of stripping]
T4 grads: after backward of a prompted loss, only .prompts has grad; DINO params none; trunk cache has no grad_fn
T5 cache: subset call (DOCO-style x[mask]) gives bitwise the same rows as the full call, no extra trunk compute
T6 native DOCO forward_and_adapt runs on PromptDINO: finite loss, prompts move, DINO weights bitwise unchanged
T7 activation memory saved for backward scales with L-k (saved-tensor bytes, batch 2), reported for k 0/12/18/21
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

torch.Tensor.cuda = lambda self, *a, **k: self  # native DOCO loss makes one scalar with .cuda()

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "imagenet"))


def main():
    if torch.cuda.is_available():
        raise SystemExit("run with CUDA_VISIBLE_DEVICES=-1")
    from research_integration.shared_trunk import prompt_dino as PD
    torch.manual_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    lc = PD.load_dinov2_lc_local()
    sd0 = {k: v.clone() for k, v in lc.state_dict().items()}
    x = torch.randn(3, 3, 224, 224)
    res, det = {}, {}
    with torch.no_grad():
        ref = lc(x)
    raws, ok1 = {}, True
    for k in (0, 12, 18, 21, 24):
        tr = PD.SharedTrunk(lc, k)
        pd = PD.PromptDINO(tr, 8)
        with torch.no_grad():
            f = pd.forward_raw_features(x)
            out = pd.vit.forward_head(f)
        raws[k] = f
        err = float((out - ref).abs().max())
        det[f"T1_err_k{k}"] = err
        ok1 &= err < 1e-4 and bool((out.argmax(1) == ref.argmax(1)).all())
    res["T1"] = ok1
    res["T2"] = all(torch.equal(raws[0], raws[k]) for k in raws)
    # T3
    tr24 = PD.SharedTrunk(lc, 24); p24 = PD.PromptDINO(tr24, 8)
    with torch.no_grad():
        res["T3"] = bool(torch.equal(p24.forward_features(x), p24.forward_raw_features(x)))
    # T4
    tr = PD.SharedTrunk(lc, 18); pd = PD.PromptDINO(tr, 8)
    f = pd.forward_features(x)
    loss = f[:, 0].pow(2).mean() + pd.vit.forward_head(f).logsumexp(1).mean()
    loss.backward()
    t, ti, raw = tr.get(x)
    res["T4"] = (pd.prompts.grad is not None and float(pd.prompts.grad.abs().sum()) > 0
                 and all(p.grad is None for p in lc.parameters()) and t.grad_fn is None and raw.grad_fn is None)
    # T5
    tr = PD.SharedTrunk(lc, 18); pd = PD.PromptDINO(tr, 8)
    with torch.no_grad():
        full = pd.forward_features(x)
        n0 = tr.stats["trunk_rows"]
        m = torch.tensor([True, False, True])
        sub = pd.forward_features(x[m])
    res["T5"] = bool(torch.equal(sub, full[m])) and tr.stats["trunk_rows"] == n0
    det["T5_stats"] = dict(tr.stats)
    # T6 native DOCO step
    import method.doco as doco
    tr = PD.SharedTrunk(lc, 18); pd = PD.PromptDINO(tr, 8)
    with torch.no_grad():
        raw_cls = pd.forward_raw_features(x)[:, 0]
    src = (raw_cls.std(0) * 0 + 1.0, raw_cls.mean(0) * 0)
    opt = torch.optim.AdamW([pd.prompts], lr=0.1)
    p0 = pd.prompts.detach().clone()
    out, l, _, _ = doco.forward_and_adapt(x, pd, opt, src, raw_cls, 0.5)
    res["T6"] = (bool(torch.isfinite(l)) and not torch.equal(p0, pd.prompts.detach()) and out.shape == (3, 1000)
                 and all(torch.equal(v, sd0[k]) for k, v in lc.state_dict().items()))
    # T7 saved activations for backward
    xb = x[:2]
    mem = {}
    for k in (0, 12, 18, 21):
        tr = PD.SharedTrunk(lc, k); pd = PD.PromptDINO(tr, 8)
        tr.get(xb)  # trunk cached (computed once, no_grad) as in a real stream batch
        tot = [0]

        def pack(tns):
            tot[0] += tns.numel() * tns.element_size(); return tns
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            f = pd.forward_features(xb)
            lo = f[:, 0].pow(2).mean()
        lo.backward()
        mem[k] = tot[0] / 2 ** 20
    det["T7_saved_MiB_batch2"] = mem
    det["T7_per64_GiB_est"] = {k: v * 32 / 1024 for k, v in mem.items()}
    res["T7"] = mem[0] > mem[12] > mem[18] > mem[21] > 0
    det["block_cost"] = {k: PD.block_cost(k) for k in (0, 12, 18, 21)}
    ok = all(res.values())
    print(json.dumps({"res": res, "detail": det}, indent=1, default=str))
    print("ALL PASS" if ok else "FAIL")
    out = REPO / "research_integration/shared_trunk/UNIT_TEST_RESULT.json"
    out.write_text(json.dumps({"res": res, "detail": det}, indent=1, default=str), encoding="utf-8")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
