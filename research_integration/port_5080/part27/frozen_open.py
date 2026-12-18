"""PART 27 A27-2: frozen-prompt logits. PromptViT with prompts = P_0(seed), never updated; inference only, fp32, eval mode.

Same build, checkpoint, P1 transform, sample lists and batch order as pace_final/source_open.py. One frozen pass serves V and A
(both start from the same P_0). The three seeds share one data pass per stream (= 3 runs). Resume-safe per domain.
Parity gate, first batch of every domain: the same ViT without prompts must reproduce the stored Source-only logits.
Output: $VRDD_5080_ROOT/PART27/frozen/<benchmark>/<stream>/s<seed>/<NN_domain>.npz (logits fp16, labels)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
TOL = 0.05   # logit units; fp16 storage step is <= 0.016 for |logit| < 32


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True, choices=["imagenet_c", "laion_c"])
    ap.add_argument("--limit", type=int, default=0, help="smoke: number of domains"); a = ap.parse_args()
    laion = a.benchmark == "laion_c"
    if laion:
        from research_integration.laion_c import patch as _lp  # noqa: F401
        from research_integration.port_5080 import laion_linux as LL
        LL.use_laion_prefix()
    from research_integration.port_5080 import build_p1 as B
    from research_integration.port_5080 import linux_paths as LP
    from research_integration.port_5080.closed_source_p3 import archived_source
    import numpy as np
    import torch
    import octta_data
    from research_integration.port_5080.part27 import part27_diag as D
    from method.vpt import PromptViT

    rt = B.rt
    if LP.sha256(B.CHECKPOINT) != B.CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    root = Path(os.environ["VRDD_5080_ROOT"]); exp = root / "PART27" / "frozen" / a.benchmark; exp.mkdir(parents=True, exist_ok=True)
    p1 = root / "LAION_P1/P1" if laion else Path(os.environ["VRDD_P1_ROOT"])
    _, ok = rt.install_target_transform("P1")
    if not ok:
        raise SystemExit("P1 transform not installed")
    LP.install_source_stats()
    src = archived_source(rt, "load_native_config")
    reps = [('"ood_doco.yaml"', '"ood_source.yaml"'), ('cfg.MODEL.ADAPTATION != "doco"', 'cfg.MODEL.ADAPTATION != "source"'),
            ("def load_native_config(", "def load_source_config(")]
    if laion:
        reps.append(('"CORRUPTION.ID_BENCHMARK", "imagenet_c"', '"CORRUPTION.ID_BENCHMARK", "laion_c"'))
    for old, new in reps:
        if src.count(old) != 1:
            raise RuntimeError(f"source config copy: {old!r} not found exactly once")
        src = src.replace(old, new)
    exec(compile(src, rt.__file__ + ":part27_load_source_config", "exec"), rt.__dict__)
    cfg, args = rt.load_source_config("places365", "P1", exp / f"config_{time.strftime('%Y%m%d%H%M%S')}", LP.DATA_ROOT, False)
    base, _ = rt.build_native_model(cfg, args); base.eval()
    vits = [m for m in base.modules() if hasattr(m, "blocks") and hasattr(m, "patch_embed")]
    assert len(vits) == 1, len(vits)
    vit = vits[0]
    P0 = {s: torch.tensor(D.p0(s), dtype=torch.float32)[None] for s in (1, 2, 3)}
    nets = {}
    for s, q in P0.items():
        n = PromptViT(vit, 8); n.prompts.data.copy_(q); nets[s] = n.cuda().eval()
    tf = octta_data._build_eval_transform(cfg)
    man_f = exp / "FROZEN_MANIFEST.json"
    man = json.loads(man_f.read_text()) if man_f.is_file() else {"checkpoint": B.CHECKPOINT_SHA256, "torch": torch.__version__, "domains": {}}
    torch.cuda.reset_peak_memory_stats(); done = 0
    for st in ST:
        for d in sorted((p1 / st / "domains").iterdir()):
            fs = {s: exp / st / f"s{s}" / f"{d.name}.npz" for s in P0}
            if all(f.is_file() for f in fs.values()):
                continue
            with np.load(d / "samples.npz", allow_pickle=False) as z:
                paths, labels = z["paths"], z["labels"]
            ids = rt.paths_hash([str(p) for p in paths])
            if ids != json.loads((d / "metrics.json").read_text())["sample_id_sha256"]:
                raise SystemExit(f"sample id mismatch {st} {d.name}")
            ref = np.load(D.SRC_ONLY / a.benchmark / st / f"{d.name}.npz")["logits"][:64].astype(np.float32)
            dl = torch.utils.data.DataLoader(B.ReplayDataset(paths, labels, tf), batch_size=64, shuffle=False, num_workers=8)
            L, Y, t0, par = {s: [] for s in P0}, [], time.perf_counter(), None
            with torch.no_grad():
                for x, y in dl:
                    x = x.cuda(non_blocking=True)
                    if par is None:
                        par = float(np.abs(vit(x).float().cpu().numpy() - ref).max())
                        if par > TOL:
                            raise SystemExit(f"parity FAIL {st} {d.name}: {par}")
                    for s, n in nets.items():
                        L[s].append(n(x).float().cpu().numpy())
                    Y.append(y.numpy())
            Y = np.concatenate(Y)
            if not np.array_equal(Y, labels):
                raise SystemExit(f"label order {st} {d.name}")
            for s, f in fs.items():
                X = np.concatenate(L[s])
                if not np.isfinite(X).all() or not torch.equal(nets[s].prompts.detach().cpu(), P0[s]):
                    raise SystemExit(f"non-finite logits or prompt changed {st} {d.name} s{s}")
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_name(f.stem + ".tmp.npz"); np.savez_compressed(tmp, logits=X.astype(np.float16), labels=Y); tmp.replace(f)
            man["domains"][f"{st}/{d.name}"] = {"n": len(Y), "seconds_3_seeds": time.perf_counter() - t0, "sample_id_sha256": ids, "parity_max_abs": par}
            man["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            man_f.write_text(json.dumps(man, indent=1)); done += 1
            print(time.strftime("%H:%M:%S"), a.benchmark, st, d.name, f"parity {par:.4f} {time.perf_counter() - t0:.0f}s", flush=True)
            if a.limit and done >= a.limit:
                return
    print("FROZEN COMPLETE", a.benchmark, len(man["domains"]), flush=True)


if __name__ == "__main__":
    main()
