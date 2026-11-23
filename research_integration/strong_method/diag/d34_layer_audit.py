"""d34 (CPU, dev only, 3060 seed 1): where do FILTERED (PO_LR) and ALL (PO_LR_ALL) start to differ inside ViT-B?
Fixed BEFORE running.
Data: Places365-C and SSB-Hard (dev); domains 00 gaussian, 03 defocus, 07 snow, 11 contrast, 14 jpeg; the last 4 batches
(152-155, P1 order) of each domain, i.e. the images closest in time to the saved end-of-domain prompt. Transform P1
(CenterCrop 224, Normalize 0.5). Arms on the SAME images: SRC (no prompt), F = PO_LR saved prompt
(boundary_state adapted_prompt_stats[2] of that domain), A = PO_LR_ALL saved prompt. Sanity: F/A final logits vs the recorded
logits of those batches (prediction agreement).
Features per layer l in {3, 6, 9, 12}: raw residual-stream CLS after block l (h) and its LayerNorm view (norm1 of block l+1,
final norm for l = 12; = the head input at l = 12).
Read-outs per stream x arm x layer (labels used ONLY for evaluation):
  norm AUROC (||h||, known positive), direction separability = 2-fold cross-fitted AUROC of the projection of u = h/||h||
  on (mean_known - mean_unknown) estimated on the other fold, within each domain; combined separability = same on the
  LayerNorm view without normalisation. Changes F -> A: median ||h_A||/||h_F|| and mean cos(h_A, h_F), knowns vs unknowns.
Interpretation rule (per stream, for dAUROC = A - F of the direction and of the norm read-out):
  LATE        if |d| at layers 3 and 6 <= 25% of |d| at layer 12 (and same sign) -> an intermediate/late adapter is plausible
  DISTRIBUTED if |d| at layer 6 >= 50% of |d| at layer 12 -> a final-CLS-only adapter is structurally limited
  otherwise MIXED.
Link to the outcome: across the 10 (stream, domain) units, Spearman of per-layer dAUROC (direction, norm) with the final
energy dAUROC(A - F) on the same images (n = 10: descriptive only).
  CUDA_VISIBLE_DEVICES=-1 <doco python> -B research_integration/strong_method/diag/d34_layer_audit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parents[3]
CKPT = R / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
            "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
STREAMS = ["places365", "ssb_hard"]
DOMS = ["00_gaussian_noise", "03_defocus_blur", "07_snow", "11_contrast", "14_jpeg_compression"]
BATCHES = [152, 153, 154, 155]
LAYERS = [3, 6, 9, 12]
ARMS = ["SRC", "F", "A"]


def forward_layers(vit, x, prompts):
    t = vit.patch_embed(x); t = vit._pos_embed(t)
    if prompts is not None:
        t = torch.cat([t[:, :1], prompts.expand(t.shape[0], -1, -1), t[:, 1:]], 1)
    t = vit.norm_pre(t)
    raw, ln = {}, {}
    for i, blk in enumerate(vit.blocks):
        t = blk(t); l = i + 1
        if l in LAYERS:
            raw[l] = t[:, 0].clone()
            ln[l] = (vit.blocks[i + 1].norm1(t[:, 0]) if l < 12 else vit.norm(t[:, 0])).clone()
    logits = vit.head(vit.norm(t)[:, 0])
    return raw, ln, logits


def cross_auc(X, kn):
    """2-fold cross-fitted mean-difference projection AUROC (labels: evaluation only)."""
    idx = np.arange(len(kn)); f = idx % 2 == 0; s = np.empty(len(kn))
    for tr, te in ((f, ~f), (~f, f)):
        d = X[tr & kn].mean(0) - X[tr & ~kn].mean(0)
        s[te] = X[te] @ d
    return 100 * roc_auc_score(kn.astype(int), s)


def main():
    import timm
    from safetensors.torch import load_file
    torch.set_grad_enabled(False)
    vit = timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=False)
    vit.load_state_dict(load_file(str(CKPT))); vit.eval()
    from torchvision import transforms as T
    tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])
    out = {"units": [], "sanity": []}
    agg = {}
    for st in STREAMS:
        z = np.load(R / f"research_integration/port_5080/p1_samples/{st}.npz")
        for dm in DOMS:
            paths = z[f"{dm}__paths"]; y = z[f"{dm}__labels"]
            idx = np.concatenate([np.arange(b * 64, (b + 1) * 64) for b in BATCHES]); kn = y[idx] >= 0
            pr = {}
            for a, arm in (("F", "PO_LR"), ("A", "PO_LR_ALL")):
                bs = torch.load(f"E:/DOCO_SM/runs/main/{st}/{arm}/{dm}/boundary_state.pt", map_location="cpu", weights_only=False)
                pr[a] = bs["adapted_prompt_stats"][2].float()
            pr["SRC"] = None
            feats = {a: {"raw": {l: [] for l in LAYERS}, "ln": {l: [] for l in LAYERS}, "logits": []} for a in ARMS}
            for s in range(0, len(idx), 64):
                x = torch.stack([tf(Image.open(paths[j]).convert("RGB")) for j in idx[s:s + 64]])
                for a in ARMS:
                    raw, ln, lg = forward_layers(vit, x, pr[a])
                    for l in LAYERS:
                        feats[a]["raw"][l].append(raw[l].numpy()); feats[a]["ln"][l].append(ln[l].numpy())
                    feats[a]["logits"].append(lg.numpy())
            F_ = {a: {k: {l: np.concatenate(v[l]).astype(np.float64) for l in LAYERS} for k, v in feats[a].items() if k != "logits"} for a in ARMS}
            LG = {a: np.concatenate(feats[a]["logits"]).astype(np.float64) for a in ARMS}
            for a, arm in (("F", "PO_LR"), ("A", "PO_LR_ALL")):
                rec = np.load(f"E:/DOCO_SM/runs/main/{st}/{arm}/{dm}/outputs.npz")["logits"][idx].astype(np.float64)
                out["sanity"].append({"stream": st, "domain": dm, "arm": a, "pred_agree": float((rec.argmax(1) == LG[a].argmax(1)).mean()),
                                      "max_abs_dlogit": float(np.abs(rec - LG[a]).max())})
            e = {a: np.log(np.exp(LG[a] - LG[a].max(1, keepdims=True)).sum(1)) + LG[a].max(1) for a in ARMS}
            unit = {"stream": st, "domain": dm, "final_energy_auc": {a: 100 * roc_auc_score(kn.astype(int), e[a]) for a in ARMS}}
            for l in LAYERS:
                for a in ARMS:
                    h = F_[a]["raw"][l]; v = F_[a]["ln"][l]; n = np.linalg.norm(h, axis=1); u = h / n[:, None]
                    unit[f"L{l}_{a}"] = {"norm_auc": 100 * roc_auc_score(kn.astype(int), n),
                                         "norm_auc_ln": 100 * roc_auc_score(kn.astype(int), np.linalg.norm(v, axis=1)),
                                         "dir_auc": cross_auc(u, kn), "comb_auc_ln": cross_auc(v, kn)}
                hF, hA = F_["F"]["raw"][l], F_["A"]["raw"][l]
                r = np.linalg.norm(hA, axis=1) / np.linalg.norm(hF, axis=1)
                c = (hA * hF).sum(1) / (np.linalg.norm(hA, axis=1) * np.linalg.norm(hF, axis=1))
                unit[f"L{l}_FA"] = {"ratio_k": float(np.median(r[kn])), "ratio_u": float(np.median(r[~kn])),
                                    "cos_k": float(c[kn].mean()), "cos_u": float(c[~kn].mean())}
            out["units"].append(unit)
            print(f"done {st} {dm}", file=sys.stderr, flush=True)
    # aggregate per stream
    summ = {}
    for st in STREAMS:
        U = [u for u in out["units"] if u["stream"] == st]
        s = {}
        for l in LAYERS:
            for a in ARMS:
                for k in ("norm_auc", "norm_auc_ln", "dir_auc", "comb_auc_ln"):
                    s[f"L{l}_{a}_{k}"] = float(np.mean([u[f"L{l}_{a}"][k] for u in U]))
            for k in ("ratio_k", "ratio_u", "cos_k", "cos_u"):
                s[f"L{l}_FA_{k}"] = float(np.mean([u[f"L{l}_FA"][k] for u in U]))
        s["final_dAUC_A_F"] = float(np.mean([u["final_energy_auc"]["A"] - u["final_energy_auc"]["F"] for u in U]))
        verdict = {}
        for k in ("dir_auc", "norm_auc", "comb_auc_ln"):
            d = {l: s[f"L{l}_A_{k}"] - s[f"L{l}_F_{k}"] for l in LAYERS}
            d12 = d[12]
            if abs(d12) < 1e-9:
                verdict[k] = "NO-EFFECT-AT-12"
            elif abs(d[6]) >= 0.5 * abs(d12):
                verdict[k] = "DISTRIBUTED"
            elif abs(d[3]) <= 0.25 * abs(d12) and abs(d[6]) <= 0.25 * abs(d12):
                verdict[k] = "LATE"
            else:
                verdict[k] = "MIXED"
            s[f"d_{k}"] = d
        s["verdict"] = verdict
        summ[st] = s
    link = {}
    fin = [u["final_energy_auc"]["A"] - u["final_energy_auc"]["F"] for u in out["units"]]
    for l in LAYERS:
        for k in ("dir_auc", "norm_auc"):
            dl = [u[f"L{l}_A"][k] - u[f"L{l}_F"][k] for u in out["units"]]
            link[f"L{l}_{k}"] = float(spearmanr(dl, fin).correlation)
    out["summary"] = summ; out["link_spearman_n10"] = link
    (R / "research_integration/strong_method/logs/d34_layer_audit.json").write_text(json.dumps(out, indent=1))
    print("sanity pred_agree min", min(x["pred_agree"] for x in out["sanity"]), "max|dlogit|", max(x["max_abs_dlogit"] for x in out["sanity"]))
    for st in STREAMS:
        s = summ[st]
        print(f"\n== {st}  final energy dAUROC(A-F) on these images: {s['final_dAUC_A_F']:+.2f}  verdict {s['verdict']}")
        print("layer | norm AUROC SRC/F/A | dir AUROC SRC/F/A | comb(LN) AUROC SRC/F/A | ratio A/F k/u | cos(A,F) k/u")
        for l in LAYERS:
            g = lambda a, k: s[f"L{l}_{a}_{k}"]  # noqa: E731
            print(f"L{l:<4}| {g('SRC','norm_auc'):5.1f} {g('F','norm_auc'):5.1f} {g('A','norm_auc'):5.1f} | "
                  f"{g('SRC','dir_auc'):5.1f} {g('F','dir_auc'):5.1f} {g('A','dir_auc'):5.1f} | "
                  f"{g('SRC','comb_auc_ln'):5.1f} {g('F','comb_auc_ln'):5.1f} {g('A','comb_auc_ln'):5.1f} | "
                  f"{s[f'L{l}_FA_ratio_k']:.3f}/{s[f'L{l}_FA_ratio_u']:.3f} | {s[f'L{l}_FA_cos_k']:.3f}/{s[f'L{l}_FA_cos_u']:.3f}")
    print("\nSpearman (n=10) per-layer dAUROC vs final energy dAUROC:", json.dumps({k: round(v, 2) for k, v in link.items()}))


if __name__ == "__main__":
    main()
