"""GEO_K full-continual helpers (PROTOCOL.md). Pure functions; no labels in any selection function."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

KNN_K = 10
DOMAINS = ("gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
           "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression")
DEV = ("shot_noise", "defocus_blur", "glass_blur")
VAL = ("gaussian_noise", "motion_blur", "zoom_blur", "frost")
TAU = 0.5453  # pp, E0034 20-step single-swap trajectory noise (macro), used as the relevance bound


@torch.no_grad()
def knn_support(raw_cls, pool_normalized, k=KNN_K):
    """Frozen GEO_K score (p3b_core.run_p3b.Evidence): mean top-k cosine of prompt-free raw CLS to the source bank."""
    return (F.normalize(raw_cls, dim=1) @ pool_normalized.T).topk(k, dim=1).values.mean(1).cpu().numpy()


def top_k_mask(support, k):
    """admission_rules._top(GEO_K): stable descending argsort, first k. k = 0 -> empty, k = n -> all."""
    support = np.asarray(support)
    k = int(k)
    if not 0 <= k <= len(support):
        raise ValueError(f"k={k} outside [0, {len(support)}]")
    mask = np.zeros(len(support), dtype=bool)
    mask[np.argsort(-support, kind="stable")[:k]] = True
    return mask


def neg_entropy(logits):
    t = torch.as_tensor(np.asarray(logits, dtype=np.float32))
    return (t.softmax(1) * t.log_softmax(1)).sum(1).numpy()


def domain_metrics(pred, score_ent, mask, labels):
    """Official P1 definitions: ACC on knowns, AUROC of the entropy score (ID positive), H = 2 A U / (A + U)."""
    known = np.asarray(labels) >= 0
    acc = float((np.asarray(pred)[known] == np.asarray(labels)[known]).mean())
    auc = float(roc_auc_score(known.astype(np.int8), np.asarray(score_ent)))
    h = 2 * acc * auc / (acc + auc) if acc + auc else 0.0
    m = np.asarray(mask, dtype=bool)
    return {"acc": acc, "auc": auc, "h": h, "fa_u": float(m[~known].mean()), "fr_s": float((~m[known]).mean()),
            "admitted": int(m.sum()), "purity": float((m & known).sum() / max(m.sum(), 1))}


def decide(dom_delta, macro):
    """Frozen rule (PROTOCOL §6). dom_delta[d]['h'] in pp; macro: dict of macro deltas in pp (h, auc, acc, fa_u)."""
    n_pos = sum(dom_delta[d]["h"] > 0 for d in DOMAINS)
    if macro["h"] >= TAU and n_pos >= 10 and macro["auc"] >= -TAU and macro["fa_u"] <= 2.0:
        v = "CONTINUAL BENEFIT SUPPORTED"
    elif macro["h"] <= 0:
        v = "CONTINUAL BENEFIT NOT SUPPORTED"
    else:
        v = "INCONCLUSIVE"
    trade = macro["acc"] > 0 and macro["auc"] < -TAU
    return v, {"domains_positive_of_15": n_pos, "acc_for_auroc_trade_flag": trade, "tau_pp": TAU}
