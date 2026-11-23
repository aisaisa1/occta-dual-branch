"""PROTOCOL_ST1 harness: native DOCO on a shared-trunk prompted DINOv2-L (5080). One process = one arm config over the
requested domains in stream order (continual, resume-safe per domain). imagenet/method/doco.py is never edited.

Arms: B0 frozen DINO | B1 DOCO (FILTERED) | B2 DOCO-ALL (every sample admitted, native routing still runs once so the
FIFO/KMeans evolve as in run_sm8 *_ALL) | S two branches on one SharedTrunk: c = B1-type (lr), d = B2-type (lr_d).
Every branch: torch.manual_seed(seed) immediately before its PromptDINO is created (identical prompt init across arms),
AdamW(lr, betas 0.9/0.999, wd 0.01), DOCO native HPs (EMA 0.999, warmup 50, pool 512, beta 0.5), train_info = DINO-space
source statistics (st_source_stats.py, hash-checked).
Outputs: $ST_ROOT/runs/<tag>/<stream>/<run_id>/<NN_domain>/{outputs.npz, metrics.json, state.pt, COMPLETE.json}

  python -B -m research_integration.shared_trunk.run_st --arm B1 --k 18 --lr 0.1 --tag tune --domains 0,3,6,9,12
  python -B -m research_integration.shared_trunk.run_st --arm S --k 18 --lr 0.03 --lr-d 0.1 --tag main
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "imagenet")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402

CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
LISTS = REPO / "research_integration/port_5080/p1_samples"
ARMS = ("B0", "B1", "B2", "S")
NATIVE = {"ema_alpha": 0.999, "warmup_step": 50, "gmm_pool_size": 512, "reg_beta": 0.5, "num_prompts": 8, "batch": 64}


class GateFailure(RuntimeError):
    pass


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha_tensors(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_id(a):
    if a.arm == "B0":
        return f"B0_s{a.seed}"
    if a.arm == "S":
        return f"S_k{a.k}_lc{a.lr:g}_ld{a.lr_d:g}_s{a.seed}"
    return f"{a.arm}_k{a.k}_lr{a.lr:g}_s{a.seed}"


def dino_transform():
    from torchvision import transforms as T
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                      T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def stream_loader(stream, index, batch=64, workers=8):
    """Yields (x, labels, paths) per batch in exact P1 sample-list order (batch b = rows 64b..64b+63)."""
    from PIL import Image
    from research_integration.port_5080 import linux_paths as LP
    z = np.load(LISTS / f"{stream}.npz", allow_pickle=False)
    key = f"{index:02d}_{CORR[index]}"
    paths = z[f"{key}__paths"].tolist(); labels = z[f"{key}__labels"]
    if len(paths) != 9984 or len(labels) != 9984:
        raise GateFailure(f"{stream}/{key}: {len(paths)} paths, expected 9984")
    tf = dino_transform()

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(LP.to_linux(paths[i])) as im:
                return tf(im.convert("RGB")), i

    dl = torch.utils.data.DataLoader(DS(), batch_size=batch, shuffle=False, num_workers=workers, drop_last=False)
    for b, (x, idx) in enumerate(dl):
        if not torch.equal(idx, torch.arange(b * batch, b * batch + x.shape[0])):
            raise GateFailure(f"batch {b} order")
        yield x, labels[b * batch:(b + 1) * batch], paths[b * batch:(b + 1) * batch]


def make_branch(doco, trunk, seed, lr, all_pop, src, device):
    torch.manual_seed(seed)
    pd = PD.PromptDINO(trunk, NATIVE["num_prompts"]).to(device)
    pd.prompts.requires_grad_(True)
    opt = torch.optim.AdamW([pd.prompts], lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    m = doco.DOCO(pd, opt, ema_alpha=NATIVE["ema_alpha"], warmup_step=NATIVE["warmup_step"],
                  gmm_pool_size=NATIVE["gmm_pool_size"], reg_beta=NATIVE["reg_beta"], lr=lr)
    m.train_info = (src["std"].to(device), src["mean"].to(device))
    m._st_log = {"own_k": None}
    if all_pop:
        orig = m._predict_id_mask

        def pim_all(ood_scores, dev, eligibility=None):
            own = orig(ood_scores, dev, eligibility)  # FIFO append + KMeans exactly once (as run_sm8 *_ALL)
            m._st_log["own_k"] = int(own.sum())
            return torch.ones_like(own, dtype=torch.bool)
        m._predict_id_mask = pim_all
    return m


def branch_state(m):
    return {"prompts": m.model.prompts.detach().cpu().clone(),
            "adapted_prompt_stats": None if m.adapted_prompt_stats is None else [t.detach().cpu().clone() for t in m.adapted_prompt_stats],
            "pool": list(m.ood_scores_pool), "model_state": {k: v.detach().cpu().clone() for k, v in m.model_state.items()},
            "optimizer_state": m.optimizer.state_dict()}


def load_branch_state(m, st, device):
    m.model.prompts = torch.nn.Parameter(st["prompts"].to(device)); m.model.prompts.requires_grad_(True)
    m.adapted_prompt_stats = None if st["adapted_prompt_stats"] is None else [t.clone() for t in st["adapted_prompt_stats"]]
    m.ood_scores_pool.clear(); m.ood_scores_pool.extend(st["pool"])
    m.model_state = {k: v.to(device) for k, v in st["model_state"].items()}
    m.optimizer = torch.optim.AdamW([m.model.prompts], lr=m.lr, betas=(0.9, 0.999), weight_decay=0.01)


def scores(logits):
    z = logits.astype(np.float64)
    zm = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(zm).sum(1)) + z.max(1)
    p = np.exp(zm); p /= p.sum(1, keepdims=True)
    negent = (p * np.log(p + 1e-300)).sum(1)
    return {"energy": lse, "ent": negent}  # higher = more known


def metrics(pred_logits, score_logits, labels):
    from sklearn.metrics import roc_auc_score
    kn = labels >= 0
    acc = 100 * float((pred_logits[kn].argmax(1) == labels[kn]).mean())
    out = {"acc": acc}
    for name, s in scores(score_logits).items():
        auc = 100 * float(roc_auc_score(kn.astype(int), s)) if (kn.any() and (~kn).any()) else float("nan")
        out[f"auc_{name}"] = auc
        out[f"h_{name}"] = 2 * acc * auc / (acc + auc) if acc + auc > 0 else 0.0
    return out


def run(a, loader=None, device=None, lc=None, src=None, root=None):
    import method.doco as doco
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    root = Path(root or os.environ.get("ST_ROOT") or (Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_ST"))
    loader = loader or stream_loader
    if src is None:
        sp = root / "src_stats_dino_l14.pt"
        meta = json.loads((root / "src_stats_dino_l14.json").read_text())
        if sha_file(sp) != meta["sha256"]:
            raise GateFailure("source stats hash")
        src = torch.load(sp, map_location="cpu", weights_only=False)
    lc = lc or PD.load_dinov2_lc_local()
    lc = lc.to(device).eval()
    w0 = sha_tensors(lc.state_dict())
    trunk = PD.SharedTrunk(lc, a.k if a.arm != "B0" else PD._blocks(lc.backbone).__len__(), max_rows=256)
    branches = {}
    if a.arm in ("B1", "S"):
        branches["c"] = make_branch(doco, trunk, a.seed, a.lr, False, src, device)
    if a.arm == "B2":
        branches["c"] = make_branch(doco, trunk, a.seed, a.lr, True, src, device)
    if a.arm == "S":
        branches["d"] = make_branch(doco, trunk, a.seed, a.lr_d, True, src, device)
    if a.batches is not None and not a.tag.startswith("smoke"):
        raise GateFailure("--batches (partial domains) only with a tag starting with 'smoke'")
    rid = run_id(a)
    base = root / "runs" / a.tag / a.stream / rid
    base.mkdir(parents=True, exist_ok=True)
    (base / "RUN.json").write_text(json.dumps({"args": vars(a), "native": NATIVE, "dino_weights_sha": w0,
                                               "src_sha": sha_tensors({"std": src["std"], "mean": src["mean"]}),
                                               "code_sha": {f: sha_file(REPO / f) for f in (
                                                   "research_integration/shared_trunk/run_st.py",
                                                   "research_integration/shared_trunk/prompt_dino.py",
                                                   "research_integration/shared_trunk/PROTOCOL_ST1.md",
                                                   "imagenet/method/doco.py")}}, indent=1, default=str))
    doms = [int(d) for d in str(a.domains).split(",")] if a.domains != "all" else list(range(15))
    prev = None
    for di in doms:
        out = base / f"{di:02d}_{CORR[di]}"
        if (out / "COMPLETE.json").is_file():
            prev = out
            continue
        if prev is not None and branches:
            pc = json.loads((prev / "COMPLETE.json").read_text())
            if sha_file(prev / "state.pt") != pc["state_sha256"]:
                raise GateFailure(f"state hash {prev}")
            st = torch.load(prev / "state.pt", map_location="cpu", weights_only=False)
            for n, m in branches.items():
                if m.adapted_prompt_stats is None and st["branches"][n]["adapted_prompt_stats"] is not None:
                    load_branch_state(m, st["branches"][n], device)
            prev = None  # loaded once; later domains continue in memory
        out.mkdir(parents=True, exist_ok=True)
        acc = {"logits": [], "logits_d": [], "used": [], "used_d": [], "labels": []}
        rows = []
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_dom = time.perf_counter()
        nb = 0
        for b, (x, lab, _) in enumerate(loader(a.stream, di)):
            if a.batches is not None and b >= a.batches:
                break
            x = x.to(device, non_blocking=True)
            trunk.clear()
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            r = {"batch": b}
            if a.arm == "B0":
                with torch.no_grad():
                    lg = branches_facade(trunk, device).forward_head(trunk.get(x)[2])
                acc["logits"].append(lg.float().cpu().numpy()); acc["used"].append(np.zeros(len(x), bool))
            else:
                for n, m in branches.items():
                    pre = None if m.adapted_prompt_stats is None else m.adapted_prompt_stats[2].clone()
                    with torch.no_grad():
                        o = m(x)
                    lg = (o[0] if isinstance(o, tuple) else o).detach().float().cpu().numpy()
                    used = (o[4].detach().cpu().numpy().astype(bool) if isinstance(o, tuple) else np.zeros(len(x), bool))
                    if not np.isfinite(lg).all():
                        raise GateFailure(f"non-finite logits {n} batch {b}")
                    post = m.adapted_prompt_stats[2] if m.adapted_prompt_stats is not None else None
                    r[f"n_used_{n}"] = int(used.sum()); r[f"own_k_{n}"] = m._st_log["own_k"]
                    r[f"step_{n}"] = float((post.double() - pre.double()).norm()) if (pre is not None and post is not None) else None
                    acc["logits" if n == "c" else "logits_d"].append(lg)
                    acc["used" if n == "c" else "used_d"].append(used)
            if device == "cuda":
                torch.cuda.synchronize()
            r["t_s"] = time.perf_counter() - t0
            rows.append(r)
            acc["labels"].append(np.asarray(lab))
            nb += 1
        runtime = time.perf_counter() - t_dom
        arr = {k: np.concatenate(v) for k, v in acc.items() if v}
        labels = arr["labels"]
        res = {"runtime_s": runtime, "batches": nb, "trunk_stats": dict(trunk.stats),
               "peak_reserved_gib": (torch.cuda.max_memory_reserved() / 2**30) if device == "cuda" else None}
        res["pred"] = metrics(arr["logits"], arr["logits"], labels)
        if "logits_d" in arr:
            res["det"] = metrics(arr["logits_d"], arr["logits_d"], labels)
            res["S"] = metrics(arr["logits"], arr["logits_d"], labels)
        np.savez_compressed(out / "outputs.npz", **{k: (v.astype(np.float16) if k.startswith("logits") else v) for k, v in arr.items()})
        (out / "batches.json").write_text(json.dumps(rows))
        (out / "metrics.json").write_text(json.dumps(res, indent=1))
        st = {"branches": {n: branch_state(m) for n, m in branches.items()}, "domain": di}
        torch.save(st, out / "state.pt")
        comp = {"complete": a.batches is None, "state_sha256": sha_file(out / "state.pt"),
                "outputs_sha256": sha_file(out / "outputs.npz")}
        (out / "COMPLETE.json").write_text(json.dumps(comp, indent=1))
        summ = res.get("S") or res["pred"]
        print("ST", rid, di, "OK", json.dumps({"acc": round(summ["acc"], 3), "auc_energy": round(summ["auc_energy"], 3),
                                                "h_energy": round(summ["h_energy"], 3), "runtime_s": round(runtime, 1),
                                                "peak_gib": res["peak_reserved_gib"]}), flush=True)
    w1 = sha_tensors(lc.state_dict())
    if w1 != w0:
        raise GateFailure("DINO weights changed")
    return base


_FACADES = {}


def branches_facade(trunk, device):
    key = (id(trunk), device)
    if key not in _FACADES:
        _FACADES[key] = PD.DinoFacade(trunk.m).to(device)
    return _FACADES[key]


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--k", type=int, default=18)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lr-d", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--stream", default="places365")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--domains", default="all")
    ap.add_argument("--batches", type=int)
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = parse()
    try:
        run(args)
    except Exception as e:  # noqa: BLE001
        print("BLOCKED", type(e).__name__, e, flush=True)
        raise SystemExit(1)
