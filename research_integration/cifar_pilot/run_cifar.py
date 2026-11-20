"""CIFAR pilot runner (PROTOCOL_CIFAR_PILOT.md): DOCO vs VRDD on CIFAR-10-C + SVHN-C with the ImageNet ViT-B/16.

The DOCO model is the native one, built by the archived runtime exactly as for Table 1 (same checkpoint, 8 prompts,
same optimizer/routing code). VRDD's arms reuse `strong_method/run_sm10.install` (PO_LR persistent AdamW, `_ALL`
admission), the code that produced the ImageNet results. Only these things are CIFAR-specific:
  - head: linear 768->10 trained on clean CIFAR-10 train CLS features (subcommand `head`);
  - source statistics: DOCO's own recipe on clean CIFAR-10 train, entropy filter log(C)/2 - 1 with C = 10;
  - input: 32x32 uint8 -> float/255 -> bilinear 224 (align_corners=False, no antialias) -> (x - 0.5) / 0.5;
  - stream: UniEnt's (severity 5, 10,000 ID + 10,000 SVHN-C per corruption, batches of 100 ID + 100 OOD, 15 corruptions
    continual).

Subcommands (repo root; env CIFAR_ROOT default E:/DOCO_CIFAR/data, DOCO_DATA_ROOT = ImageNet data root for the build):
  features  extract clean CIFAR-10 train/test CLS features (GPU)
  head      train the linear head on the train features (L-BFGS), report clean test accuracy
  gate      implementation gate on ImageNet (P1 sample list, Places365 domain 0, 20 batches, bitwise vs the P1 cache)
  run       --arm {SRC,A0,PO_LR,PO_LR_ALL}: one continual pass over the 15 corruptions, saves outputs
  report    metrics per corruption + VRDD composite + decision rule
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"
CIFAR_ROOT = Path(os.environ.get("CIFAR_ROOT", "E:/DOCO_CIFAR/data"))
DOCO_DATA_ROOT = Path(os.environ.get("DOCO_DATA_ROOT", r"D:\datasets\DOCO"))
CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
               "snow", "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
N_EX, N_SVHN, SEV = 10000, 26032, 5
B_ID = B_OOD = 32  # amendment B1: 64-image batches (UniEnt 100+100 does not fit 12 GB with ViT-B backward)
NUM_CLASSES = 10


# ----------------------------------------------------------------------------------------------------------- data
def cifar10_clean(split):
    import pickle
    d = CIFAR_ROOT / "cifar-10-batches-py"
    files = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    xs, ys = [], []
    for f in files:
        with open(d / f, "rb") as fh:
            e = pickle.load(fh, encoding="latin1")
        xs.append(np.asarray(e["data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.append(np.asarray(e["labels"], np.int64))
    return np.concatenate(xs), np.concatenate(ys)


def cifar10c(corruption):
    x = np.load(CIFAR_ROOT / "CIFAR-10-C" / f"{corruption}.npy", mmap_mode="r")[(SEV - 1) * 10000:SEV * 10000][:N_EX]
    y = np.load(CIFAR_ROOT / "CIFAR-10-C" / "labels.npy")[(SEV - 1) * 10000:SEV * 10000][:N_EX].astype(np.int64)
    return np.ascontiguousarray(x), y


def svhnc(corruption):
    # UniEnt data.load_svhn_c with one corruption: severity block, first n examples, no shuffle
    x = np.load(CIFAR_ROOT / "SVHN-C" / f"{corruption}.npy", mmap_mode="r")[(SEV - 1) * N_SVHN:SEV * N_SVHN][:N_EX]
    return np.ascontiguousarray(x)


def prep(x_uint8_nhwc, device):
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(np.ascontiguousarray(x_uint8_nhwc)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=False)
    return (x - 0.5) / 0.5


# ---------------------------------------------------------------------------------------------------------- model
def seed_all(s=1):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_native(src_stat_fn=None):
    """Native DOCO+P1 model via the archived runtime. src_stat_fn replaces DOCO.obtain_src_stat (None = native)."""
    import torch
    from research_integration import e0028_compat
    rt = e0028_compat.install_runtime()
    from method import doco as D
    orig = D.DOCO.obtain_src_stat
    if src_stat_fn is not None:
        D.DOCO.obtain_src_stat = src_stat_fn
    try:
        rt.install_target_transform("P1")
        cfg, args = rt.load_native_config("places365", "P1", OUT / "_cfg", DOCO_DATA_ROOT, False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        model, _ = rt.build_native_model(cfg, args)
    finally:
        D.DOCO.obtain_src_stat = orig
    from octta_main import reset_model_if_needed  # native stream start (run_stream: domain 0 reset)
    reset_model_if_needed(model, 0)
    model.eval()
    return model, cfg, rt


def load_head(device):
    import torch
    st = torch.load(HERE / "head.pt", map_location="cpu")
    h = torch.nn.Linear(768, NUM_CLASSES)
    h.load_state_dict(st["state_dict"])
    return h.to(device).eval()


def cifar_src_stat(self, data_path, num_samples=300):
    """DOCO.obtain_src_stat with clean CIFAR-10 train and the CIFAR head; entropy filter log(C)/2 - 1 (C = 10)."""
    import torch
    dev = next(self.model.parameters()).device
    self.model.vit.head = load_head(dev)
    x, y = cifar10_clean("train")
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.as_tensor(x), torch.as_tensor(y)),
                                         batch_size=64, shuffle=True)  # global RNG, as native
    feats, num = [], 0
    thr = math.log(NUM_CLASSES) / 2 - 1
    with torch.no_grad():
        for xb, _ in loader:
            raw = self.model.forward_raw_features(prep(xb.numpy(), dev))
            logits = self.model.vit.forward_head(raw)
            p = logits.softmax(1)
            ent = -(p * logits.log_softmax(1)).sum(1)
            sel = torch.where(ent < thr)[0]
            if sel.numel() == 0:
                continue
            feats.append(raw[sel, 0]); num += sel.numel()
            if num >= num_samples:
                break
    f = torch.cat(feats)[:num_samples]
    self.train_info = torch.std_mean(f, dim=0)
    self._cifar_src_n = int(f.shape[0])


# -------------------------------------------------------------------------------------------------------- metrics
def uniEnt_metrics(acc_correct, y_true_id, score, score_ind, score_ood, pred, y_ind):
    from scipy import interpolate
    from sklearn import metrics
    auroc = metrics.roc_auc_score(y_true_id, score)
    fpr, tpr, _ = metrics.roc_curve(y_true_id, score)
    fpr95 = float(interpolate.interp1d(tpr, fpr)(0.95))
    return auroc, fpr95, oscr(score_ind, score_ood, pred, y_ind)


def oscr(score_ind, score_ood, pred, y_ind):
    """Vectorised UniEnt get_oscr (same thresholds, same trapezoid)."""
    score = np.concatenate((score_ind, score_ood))
    t = -np.sort(-score)
    so = np.sort(score_ood)
    corr = np.sort(score_ind[pred == y_ind])
    fpr = (len(so) - np.searchsorted(so, t, side="left")) / len(score_ood)     # score_ood >= t
    ccr = (len(corr) - np.searchsorted(corr, t, side="right")) / len(score_ind)  # score_ind > t and correct
    f = np.concatenate(([0.0], fpr, [1.0])); c = np.concatenate(([0.0], ccr, [1.0]))
    roc = sorted(zip(f, c), reverse=True)
    r = np.array(roc)
    n = len(score)
    return float(((r[:n, 0] - r[1:n + 1, 0]) * (r[:n, 1] + r[1:n + 1, 1]) / 2.0).sum())


def energy(logits):
    l = logits.astype(np.float64); m = l.max(1)
    return m + np.log(np.exp(l - m[:, None]).sum(1))


# ------------------------------------------------------------------------------------------------------ commands
def cmd_features(a):
    import torch
    seed_all(1)
    model, _, _ = build_native(src_stat_fn=lambda self, data_path, num_samples=300: None)
    dev = next(model.parameters()).device
    out = {}
    for split in ("train", "test"):
        x, y = cifar10_clean(split)
        fs = []
        with torch.no_grad():
            for i in range(0, len(x), 250):
                fs.append(model.model.forward_raw_features(prep(x[i:i + 250], dev))[:, 0].float().cpu())
        out[f"{split}_x"], out[f"{split}_y"] = torch.cat(fs).numpy(), y
        print(split, out[f"{split}_x"].shape)
    np.savez(HERE / "cifar10_features.npz", **out)


def cmd_head(a):
    import torch
    torch.manual_seed(0)
    z = np.load(HERE / "cifar10_features.npz")
    X, Y = torch.tensor(z["train_x"]), torch.tensor(z["train_y"])
    h = torch.nn.Linear(768, NUM_CLASSES)
    opt = torch.optim.LBFGS(h.parameters(), lr=1.0, max_iter=100, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(h(X), Y) + 1e-4 * h.weight.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        tr = (h(X).argmax(1) == Y).float().mean().item()
        te = (h(torch.tensor(z["test_x"])).argmax(1) == torch.tensor(z["test_y"])).float().mean().item()
    torch.save({"state_dict": h.state_dict(), "train_acc": tr, "clean_test_acc": te, "l2": 1e-4, "iters": 100}, HERE / "head.pt")
    print(json.dumps({"train_acc": tr, "clean_test_acc": te}))


def cmd_gate(a):
    """ImageNet Places365 domain 0, first 20 batches, P1 sample list: logits must equal the P1 cache bitwise."""
    import torch
    from research_integration.port_5080 import build_p1 as B  # replay dataset + lists (VRDD_DATA_ROOT)
    import octta_data
    p1 = Path(a.p1_root) / "places365" / "domains" / "00_gaussian_noise"
    seed_all(1)
    # The 3060 source statistics (PROTOCOL_PARITY_5080 amendment A1). On the 3060 they equal the native ones; on the
    # 5080 the P1 cache was built with them, so the gate compares like with like on both machines.
    B.LP.install_source_stats()
    model, cfg, rt = build_native()
    lists = B.load_lists("places365")["gaussian_noise"]
    ds = B.ReplayDataset(lists["paths"], lists["labels"], octta_data._build_eval_transform(cfg))
    g = torch.Generator(); g.manual_seed(int(cfg.RNG_SEED))
    dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, drop_last=True, generator=g)
    ref = np.load(p1 / "samples.npz")["logits"]
    ok = True
    with torch.no_grad():
        for b, (x, _) in enumerate(dl):
            if b >= 20:
                break
            lg = model(x.cuda())[0].float().cpu().numpy()
            eq = bool(np.array_equal(lg, ref[b * 64:(b + 1) * 64]))
            ok &= eq
            print(f"batch {b:2d} bitwise {eq}  max|d| {float(np.abs(lg - ref[b * 64:(b + 1) * 64]).max()):.3g}")
    print(json.dumps({"gate": "PASS" if ok else "FAIL"}))
    return 0 if ok else 2


def cmd_run(a):
    import torch
    from research_integration.strong_method import run_sm10 as S
    out = OUT / a.arm
    if (out / "COMPLETE.json").is_file():
        print("already complete"); return 0
    out.mkdir(parents=True, exist_ok=True)
    seed_all(1)
    model, cfg, rt = build_native(src_stat_fn=cifar_src_stat)
    dev = next(model.parameters()).device
    info = {"arm": a.arm, "src_n": getattr(model, "_cifar_src_n", None), "head": str(HERE / "head.pt"),
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "batch": [B_ID, B_OOD]}
    po = S.PersistentAdamW(None) if a.arm == "PO_LR" else (S.PersistentAdamW(None) if a.arm == "PO_LR_ALL" else None)
    if a.arm != "SRC":
        alog = S.install(model, a.arm, po, None)
    t0 = time.perf_counter()
    for c in CORRUPTIONS:
        xi, yi = cifar10c(c); xo = svhnc(c)
        L, U = [], []
        for b in range(N_EX // B_ID):
            x = np.concatenate([xi[b * B_ID:(b + 1) * B_ID], xo[b * B_OOD:(b + 1) * B_OOD]])
            xt = prep(x, dev)
            with torch.no_grad():
                if a.arm == "SRC":
                    lg = model.model.vit.forward_head(model.model.forward_raw_features(xt)); used = torch.zeros(len(x), dtype=torch.bool)
                else:
                    o = model(xt); lg, used = o[0], o[4]
            if po is not None:
                po.harvest()
            L.append(lg.float().cpu().numpy()); U.append(used.cpu().numpy().astype(bool))
        logits = np.concatenate(L); used = np.concatenate(U)
        labels = np.concatenate([np.stack([yi[b * B_ID:(b + 1) * B_ID], np.full(B_OOD, -1)]).ravel() for b in range(N_EX // B_ID)])
        np.savez_compressed(out / f"{c}.npz", logits=logits, used=used, labels=labels)
        k = labels >= 0
        print(f"{a.arm} {c:18s} acc {100 * (logits.argmax(1)[k] == labels[k]).mean():6.2f}  admitted {used.mean():.3f}  "
              f"t {time.perf_counter() - t0:7.1f}s", flush=True)
    info["runtime_s"] = time.perf_counter() - t0
    (out / "COMPLETE.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return 0


def metrics_for(cls_dir, det_dir):
    rows = []
    for c in CORRUPTIONS:
        zc = np.load(cls_dir / f"{c}.npz"); zd = np.load(det_dir / f"{c}.npz")
        y = zc["labels"]; k = y >= 0
        if not np.array_equal(y, zd["labels"]):
            raise SystemExit("label order differs between arms")
        pred = zc["logits"].argmax(1); acc = float((pred[k] == y[k]).mean())
        s = energy(zd["logits"])
        auroc, fpr95, osc = uniEnt_metrics(None, k.astype(int), s, s[k], s[~k], pred[k], y[k])
        rows.append({"corruption": c, "acc": 100 * acc, "auroc": 100 * auroc, "fpr95": 100 * fpr95, "oscr": 100 * osc,
                     "h": 2 * 100 * acc * 100 * auroc / (100 * acc + 100 * auroc)})
    mean = {m: float(np.mean([r[m] for r in rows])) for m in ("acc", "auroc", "fpr95", "oscr", "h")}
    return mean, rows


def cmd_report(a):
    res = {}
    for name, (c, d) in {"SRC": ("SRC", "SRC"), "DOCO": ("A0", "A0"), "VRDD": ("PO_LR", "PO_LR_ALL")}.items():
        if (OUT / c / "COMPLETE.json").is_file() and (OUT / d / "COMPLETE.json").is_file():
            res[name] = metrics_for(OUT / c, OUT / d)
            m = res[name][0]
            print(f"{name:5s} ACC {m['acc']:6.2f}  AUROC {m['auroc']:6.2f}  FPR95 {m['fpr95']:6.2f}  OSCR {m['oscr']:6.2f}  H {m['h']:6.2f}")
    if "DOCO" in res and "VRDD" in res:
        d, v = res["DOCO"][0], res["VRDD"][0]
        verdict = "PASS" if (v["h"] - d["h"] >= 1.0 and v["acc"] >= d["acc"] - 0.30) else "REJECT"
        res["decision"] = {"dH": v["h"] - d["h"], "dACC": v["acc"] - d["acc"], "dAUROC": v["auroc"] - d["auroc"], "verdict": verdict}
        print(json.dumps(res["decision"]))
    (HERE / "PILOT_RESULTS.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("features"); sp.add_parser("head"); sp.add_parser("report")
    g = sp.add_parser("gate"); g.add_argument("--p1-root", default="E:/DOCO_PREPROCESSING/FULL_TABLE1_CLEAN/P1")
    r = sp.add_parser("run"); r.add_argument("--arm", required=True, choices=["SRC", "A0", "PO_LR", "PO_LR_ALL"])
    a = ap.parse_args()
    sys.exit({"features": cmd_features, "head": cmd_head, "gate": cmd_gate, "run": cmd_run, "report": cmd_report}[a.cmd](a) or 0)
