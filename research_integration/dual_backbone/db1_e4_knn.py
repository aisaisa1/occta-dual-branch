"""DB1-DEV stage E4 (PROTOCOL_DB1_DEV.md, Amendment D2): kNN-OOD score from frozen DINOv2-L/14 features.

  extract (GPU): python -B -m research_integration.dual_backbone.db1_e4_knn extract --streams places365 ssb_hard
  analyze (CPU): python -B -m research_integration.dual_backbone.db1_e4_knn analyze --streams places365 ssb_hard

extract: CLS features (backbone of dinov2_vitl14_lc, L2-normalised later) of every stream sample (P1 sample-list order) and
of a source bank of BANK_PER_CLASS clean ImageNet-*train* images per class (first files in sorted order of each class
folder; never ImageNet val, whose clean images are the test ID samples). Also re-computes the logits and checks them
against the DB0 cache (same model, same transform).
analyze: kNN score = cosine similarity to the K-th nearest bank feature (Sun et al. 2022 style; higher = more known).
Fused with the adapting branch's energy by the causal running z-score (ZRUN). Labels only for evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

OUT = Path(os.environ.get("DB0_OUT", "/media/aisya/Data/DOCO_5080/DB0"))
FEAT = OUT / "E4_dinov2_l14"
DATA = Path(os.environ.get("VRDD_DATA_ROOT", "/media/aisya/Data/Dual Branch/data"))
BANK_PER_CLASS = 10
K = 10
CAND = "dinov2_l14_lc"


def extract(streams):
    import torch
    from PIL import Image
    from torchvision import transforms as T
    from research_integration.dual_backbone.stage0_infer import CORR, LISTS
    from research_integration.port_5080 import linux_paths as LP

    torch.backends.cuda.matmul.allow_tf32 = False
    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14_lc", pretrained=True).eval().cuda()
    tf = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    class DS(torch.utils.data.Dataset):
        def __init__(self, paths, mapper):
            self.paths, self.mapper = paths, mapper

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            with Image.open(self.mapper(self.paths[i])) as im:
                return tf(im.convert("RGB"))

    def run(paths, mapper):
        dl = torch.utils.data.DataLoader(DS(paths, mapper), batch_size=128, shuffle=False, num_workers=8)
        F, L = [], []
        with torch.no_grad():
            for x in dl:
                x = x.cuda(non_blocking=True)
                f = m.backbone(x)                      # CLS token (x_norm_clstoken), 1024-d
                L.append(m(x).float().cpu().numpy().astype(np.float16))
                F.append(f.float().cpu().numpy().astype(np.float16))
        return np.concatenate(F), np.concatenate(L)

    FEAT.mkdir(parents=True, exist_ok=True)
    meta = {}
    bank_f = FEAT / "bank.npz"
    if not bank_f.is_file():
        root = DATA / "ImageNet" / "train"
        if not root.is_dir():
            raise SystemExit(f"ImageNet train not found at {root}; E4 needs clean source images (not val)")
        classes = sorted(d.name for d in root.iterdir() if d.is_dir())
        if len(classes) != 1000:
            raise SystemExit(f"expected 1000 class folders in {root}, found {len(classes)}")
        paths = []
        for c in classes:
            files = sorted(p.name for p in (root / c).iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
            if len(files) < BANK_PER_CLASS:
                raise SystemExit(f"class {c} has {len(files)} images")
            paths += [str(root / c / f) for f in files[:BANK_PER_CLASS]]
        t0 = time.perf_counter()
        F, _ = run(paths, lambda p: p)
        np.savez(bank_f, feats=F, classes=np.array(classes))
        meta["bank"] = {"n": len(paths), "per_class": BANK_PER_CLASS, "seconds": time.perf_counter() - t0}
        print(f"bank {len(paths)} done", flush=True)
    for st in streams:
        z = np.load(LISTS / f"{st}.npz", allow_pickle=False)
        (FEAT / st).mkdir(exist_ok=True)
        for i, c in enumerate(CORR):
            k = f"{i:02d}_{c}"
            f = FEAT / st / f"{k}.npz"
            if f.is_file():
                continue
            t0 = time.perf_counter()
            F, L = run(z[f"{k}__paths"].tolist(), LP.to_linux)
            ref = np.load(OUT / CAND / st / f"{k}.npz")["logits"]
            dmax = float(np.abs(L.astype(np.float32) - ref.astype(np.float32)).max())
            if dmax > 0.05:
                raise SystemExit(f"logits differ from DB0 cache on {st} {k}: max |d| {dmax}")
            np.savez(f, feats=F, labels=z[f"{k}__labels"])
            meta[f"{st}/{k}"] = {"seconds": time.perf_counter() - t0, "logit_max_abs_diff_vs_db0": dmax}
            print(f"{st} {k} done {time.perf_counter() - t0:.1f}s dlogit {dmax:.4f}", flush=True)
    old = json.loads((FEAT / "META.json").read_text()) if (FEAT / "META.json").is_file() else {}
    old.update(meta)
    (FEAT / "META.json").write_text(json.dumps(old, indent=1))


def analyze(streams):
    from sklearn.metrics import roc_auc_score
    from research_integration.dual_backbone.db1_e1_fusion import CORR, P1, RUNS, RunningZ, h, logsm, lse

    bank = np.load(FEAT / "bank.npz")["feats"].astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    res = {}
    for base in ("VRDD", "DOCO"):
        for st in streams:
            zs = {n: RunningZ() for n in ("e_base", "e_cand", "knn", "e_base2", "knn2", "e_base3", "e_cand3", "knn3")}
            rows = []
            for i, c in enumerate(CORR):
                k = f"{i:02d}_{c}"
                fz = np.load(FEAT / st / f"{k}.npz")
                y = fz["labels"]
                f = fz["feats"].astype(np.float32)
                f /= np.linalg.norm(f, axis=1, keepdims=True)
                sims = f @ bank.T
                knn = np.partition(sims, -K, axis=1)[:, -K]          # K-th largest cosine similarity
                Lc = np.load(OUT / CAND / st / f"{k}.npz")["logits"]
                z1 = np.load(P1 / st / "domains" / k / "samples.npz")
                assert np.array_equal(z1["labels"], y)
                if base == "DOCO":
                    Lcls = Ldet = z1["logits"]
                else:
                    Lcls = np.load(RUNS / st / "PO_LR" / k / "outputs.npz")["logits"]
                    Ldet = np.load(RUNS / st / "PO_LR_ALL" / k / "outputs.npz")["logits"]
                kn = y >= 0
                eb, ec = lse(Ldet), lse(Lc)
                acc = float((((logsm(Lcls) + logsm(Lc)) / 2).argmax(1)[kn] == y[kn]).mean())  # LOGP (D1)
                s = {
                    "BASE": eb,
                    "KNN": knn,
                    "ZRUN_E": zs["e_base"](eb) + zs["e_cand"](ec),                       # D1 detection rule
                    "ZRUN_KNN": zs["e_base2"](eb) + zs["knn2"](knn),
                    "ZRUN_E_KNN": zs["e_base3"](eb) + zs["e_cand3"](ec) + zs["knn3"](knn),
                }
                r = {"domain": k, "acc_LOGP": acc}
                for n, v in s.items():
                    r[f"auc_{n}"] = float(roc_auc_score(kn, v))
                    r[f"H_{n}"] = h(acc, r[f"auc_{n}"])
                rows.append(r)
            mean = {key: 100 * float(np.mean([r[key] for r in rows])) for key in rows[0] if key != "domain"}
            res[f"{base}/{st}"] = {"mean": mean, "rows": rows}
    names = ["BASE", "KNN", "ZRUN_E", "ZRUN_KNN", "ZRUN_E_KNN"]
    print(f"E4 kNN-OOD (bank {BANK_PER_CLASS}/class ImageNet train, K={K}); ACC = LOGP fusion with {CAND}")
    for base in ("VRDD", "DOCO"):
        print(f"--- {base}")
        print("  AUROC      " + "".join(f"{n:>12s}" for n in names) + "   | H " + "".join(f"{n:>12s}" for n in names))
        for st in streams + ["DEV"]:
            if st == "DEV":
                mm = {key: np.mean([res[f"{base}/{s}"]["mean"][key] for s in streams]) for key in res[f"{base}/{streams[0]}"]["mean"]}
            else:
                mm = res[f"{base}/{st}"]["mean"]
            print(f"  {st[:10]:10s} " + "".join(f"{mm[f'auc_{n}']:12.2f}" for n in names) + "   |   "
                  + "".join(f"{mm[f'H_{n}']:12.2f}" for n in names) + f"   ACC {mm['acc_LOGP']:.2f}")
    (OUT / "DB1_E4_RESULTS.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "analyze"])
    ap.add_argument("--streams", nargs="+", default=["places365", "ssb_hard"])
    a = ap.parse_args()
    extract(a.streams) if a.cmd == "extract" else analyze(a.streams)


if __name__ == "__main__":
    main()
