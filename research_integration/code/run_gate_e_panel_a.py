"""Gate E Panel A: OFCL-native assimilation decision metrics.

Consumes two saved OFCL states (unmodified native artifacts):
  E0: output_full task1 checkpoint + task1_mob  (post-T0, 60 anchors)
  E2: panelA full 200-epoch assimilation run     (post-T1, 65 anchors,
      trained by unmodified research/.../t1_assimilation_smoke.py)

Pools (identical for both states, from the native dataloader):
  old   = task0 val (base 60 classes, 3000 imgs)
  novel = task1 val (T1 5 classes, 500 imgs, verified supports seen in train)
  unk2  = task2 val (T2 5 classes, 500 imgs, still-unknown after assimilation)

Rules compared:
  E2_head   : native closed-set head argmax (unmasked + cumulative-masked)
  E0/E2_mob : native MOB (nearest anchor, accept iff d < R_c)  engine_open.py:231-250
  E1_ncm    : control = NCM prototypes on OFCL features (anchors + novel
              support means), global threshold tau dev-calibrated on unk2-cal
              half for FA_U <= 5% (no prompt/head training at all).
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

REPO = Path(r"C:\Users\s2\cl try\OFCL\OFCL")
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.backends.cudnn as cudnn  # noqa: E402
from timm.models import create_model  # noqa: E402

import engine_open  # noqa: E402
import models  # noqa: E402  registers vit_base_patch16_224
from dataloader import dataloader  # noqa: E402

T0_CKPT = REPO / "output_full/checkpoint/task1_checkpoint.pth"
T0_MOB = REPO / "output_full_ksu/mob_state/task1_mob.pth"


def build_models(args, device):
    original_model = create_model(
        args.model, pretrained=args.pretrained, num_classes=args.n_classes,
        drop_rate=args.drop, drop_path_rate=args.drop_path, drop_block_rate=None,
    )
    model = create_model(
        args.model, pretrained=args.pretrained, num_classes=args.n_classes,
        drop_rate=args.drop, drop_path_rate=args.drop_path, drop_block_rate=None,
        prompt_length=args.prompt_length, embedding_key=args.embedding_key,
        prompt_init=args.prompt_key_init, prompt_pool=args.prompt_pool,
        prompt_key=args.prompt_key, pool_size=args.pool_size, top_k=args.top_k,
        batchwise_prompt=args.batchwise_prompt, prompt_key_init=args.prompt_key_init,
        head_type=args.head_type, use_prompt_mask=args.use_prompt_mask,
        ways=args.ways, num_tasks=args.n_tasks,
    )
    original_model.to(device).eval()
    model.to(device)
    for p in original_model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():
        if n.startswith(tuple(args.freeze)):
            p.requires_grad = False
    model.eval()
    return original_model, model


def load_state(model, ckpt, mob, device, task_id):
    ck = torch.load(str(ckpt), map_location="cpu")
    model.load_state_dict(ck["model"], strict=True)
    m = torch.load(str(mob), map_location="cpu")
    engine_open.anchor_dict = {int(k): v.to(device) for k, v in m["anchor_dict"].items()}
    engine_open.R_dict = {int(k): float(v) for k, v in m["R_dict"].items()}
    return task_id


@torch.no_grad()
def collect_pool(model, original_model, loader, device, task_id, args):
    """Per-sample pre_logits, head logits, targets, MOB pred/margin/open."""
    feats, logits, targets = [], [], []
    for images, y in loader:
        images = images.to(device)
        out0 = original_model(images)
        out = model(images, task_id=task_id, cls_features=out0["pre_logits"], train=False)
        feats.append(out["pre_logits"].float().cpu().numpy())
        logits.append(out["logits"].float().cpu().numpy())
        targets.append(y.numpy())
    feats = np.concatenate(feats)
    logits = np.concatenate(logits)
    targets = np.concatenate(targets)

    anchors = engine_open.anchor_dict
    radii = engine_open.R_dict
    cls = sorted(anchors)
    A = torch.stack([anchors[c] for c in cls]).float().cpu()
    R = torch.tensor([radii[c] for c in cls], dtype=torch.float32)
    d = torch.cdist(torch.from_numpy(feats), A)
    mind, idx = torch.min(d, dim=1)
    cls_t = torch.tensor(cls, dtype=torch.long)
    mob_pred = cls_t[idx].numpy()
    margins = (mind - R[idx]).numpy()
    return dict(feats=feats, logits=logits, targets=targets,
                mob_pred=mob_pred, margins=margins,
                mob_open=(margins < 0))


def acc(pred, y):
    return float((pred == y).mean())


def masked_acc(logits, y, mask):
    """Top-1 with logits restricted to `mask` (global class ids, possibly
    non-contiguous); maps local argmax index back to global id."""
    m = logits[:, mask]
    pred = np.asarray(mask)[m.argmax(axis=1)]
    return float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panelA_dir",
                    default=r"C:\Users\s2\cl try\DOCO\research_integration\cache\panelA_ofcl_full_20261017")
    ap.add_argument("--out_csv",
                    default=r"C:\Users\s2\cl try\DOCO\research_integration\results\panelA_ofcl_native.csv")
    ap.add_argument("--out_json", default=None)
    args_cli = ap.parse_args()

    t_start = time.time()
    panel = Path(args_cli.panelA_dir)
    e2_ckpt = panel / "checkpoint/task2_smoke_checkpoint.pth"
    e2_mob = panel / "mob_state/task2_mob.pth"
    for p in (T0_CKPT, T0_MOB, e2_ckpt, e2_mob):
        if not p.exists():
            sys.exit(f"missing input: {p}")

    ck0 = torch.load(str(T0_CKPT), map_location="cpu")
    args = ck0["args"]
    args.output_dir = ""  # never write

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    cudnn.benchmark = True
    device = torch.device(args.device)

    data_loader, class_mask = dataloader(args)
    pools_old = data_loader[0]["val"]
    pools_novel = data_loader[1]["val"]
    pools_unk2 = data_loader[2]["val"]

    cum60 = list(class_mask[0])
    cum65 = list(class_mask[0]) + list(class_mask[1])

    original_model, model = build_models(args, device)

    states = {
        "E0": dict(ckpt=T0_CKPT, mob=T0_MOB, task_id=0),
        "E2": dict(ckpt=e2_ckpt, mob=e2_mob, task_id=1),
    }
    data = {}
    for name, st in states.items():
        tid = load_state(model, st["ckpt"], st["mob"], device, st["task_id"])
        data[name] = {
            "old": collect_pool(model, original_model, pools_old, device, tid, args),
            "novel": collect_pool(model, original_model, pools_novel, device, tid, args),
            "unk2": collect_pool(model, original_model, pools_unk2, device, tid, args),
        }
        print(f"[{name}] pools collected "
              f"(anchors={len(engine_open.anchor_dict)})", flush=True)

    # ---- E1 control: NCM prototypes on OFCL T0 features ----
    # novel support means through the T0 model (no training whatsoever)
    sup_feats, sup_labels = [], []
    with torch.no_grad():
        for images, y in data_loader[1]["train"]:
            images = images.to(device)
            out0 = original_model(images)
            out = model(images, task_id=0, cls_features=out0["pre_logits"], train=False)
            sup_feats.append(out["pre_logits"].float().cpu().numpy())
            sup_labels.append(y.numpy())
    sup_feats = np.concatenate(sup_feats)
    sup_labels = np.concatenate(sup_labels)

    # reload E0 anchors explicitly (engine_open globals currently hold E2's)
    mob0 = torch.load(str(T0_MOB), map_location="cpu")
    old_proto = {int(k): v.numpy() for k, v in mob0["anchor_dict"].items()}
    novel_proto = {}
    for c in sorted(set(sup_labels.tolist())):
        novel_proto[int(c)] = sup_feats[sup_labels == c].mean(axis=0)
    proto_ids = sorted(list(old_proto) + list(novel_proto))
    P = np.stack([old_proto.get(c, novel_proto.get(c)) for c in proto_ids])

    def ncm_dists(feats):
        # L2 nearest-prototype distance (same geometry family as MOB cdist)
        d = np.linalg.norm(feats[:, None, :] - P[None, :, :], axis=2)
        idx = d.argmin(axis=1)
        return d.min(axis=1), np.array(proto_ids)[idx], idx

    # dev-calibration: unk2 half cal / half eval (loader is SequentialSampler).
    # distance rule: accept iff d < tau; FA_U = P(d_U < tau) <= 0.05
    #   -> tau = 5th percentile of unknown-cal distances.
    d_u, p_u, _ = ncm_dists(data["E0"]["unk2"]["feats"])
    is_cal = np.arange(len(d_u)) % 2 == 0
    tau = float(np.quantile(d_u[is_cal], 0.05))
    fa_cal = float((d_u[is_cal] < tau).mean())

    rows = []

    def add(rule, state, old_acc_c, novel_acc_c, old_acc_m, novel_acc_m,
            old_accept, novel_accept, unk2_reject, novel_acc_given_accept=None,
            note=""):
        rows.append({
            "state": state, "rule": rule,
            "old_acc_closed": round(old_acc_c, 4),
            "novel_acc_closed": round(novel_acc_c, 4),
            "old_acc_masked": round(old_acc_m, 4),
            "novel_acc_masked": round(novel_acc_m, 4),
            "old_accept_rate": None if old_accept is None else round(old_accept, 4),
            "novel_accept_rate": None if novel_accept is None else round(novel_accept, 4),
            "unk2_reject_rate": None if unk2_reject is None else round(unk2_reject, 4),
            "novel_acc_given_accept": (None if novel_acc_given_accept is None
                                       else round(novel_acc_given_accept, 4)),
            "note": note,
        })

    for name in ("E0", "E2"):
        d = data[name]
        # closed-set head metrics (unmasked + cumulative-masked).
        # novel is always masked to the would-be cumulative space (60+5=65):
        # at E0 the 5 novel head rows are untrained, so this measures the
        # random-head baseline in the correct label space.
        old_acc_c = acc(d["old"]["logits"].argmax(axis=1), d["old"]["targets"])
        novel_acc_c = acc(d["novel"]["logits"].argmax(axis=1), d["novel"]["targets"])
        old_acc_m = masked_acc(d["old"]["logits"], d["old"]["targets"], cum60)
        novel_acc_m = masked_acc(d["novel"]["logits"], d["novel"]["targets"], cum65)
        add(f"{name}_head", name, old_acc_c, novel_acc_c, old_acc_m, novel_acc_m,
            None, None, None, note="closed-set head argmax (native evaluate)")

        # native MOB rule
        n_open = d["novel"]["mob_open"]
        novel_cond = (acc(d["novel"]["mob_pred"][n_open],
                          d["novel"]["targets"][n_open])
                      if n_open.any() else None)
        add(f"{name}_mob", name,
            acc(d["old"]["mob_pred"], d["old"]["targets"]),
            acc(d["novel"]["mob_pred"], d["novel"]["targets"]),
            old_acc_m, novel_acc_m,
            float(d["old"]["mob_open"].mean()),
            float(n_open.mean()),
            float((~d["unk2"]["mob_open"]).mean()),
            novel_acc_given_accept=novel_cond,
            note="nearest-anchor accept iff d < R_c (engine_open.open_classfier)")

    # E1 NCM control on the E0 (T0) feature space, dev-calibrated tau
    d_old, p_old, _ = ncm_dists(data["E0"]["old"]["feats"])
    d_nov, p_nov, _ = ncm_dists(data["E0"]["novel"]["feats"])
    novel_acc_ncm = acc(p_nov, data["E0"]["novel"]["targets"])
    old_acc_ncm = acc(p_old, data["E0"]["old"]["targets"])
    add("E1_ncm_globaltau", "E0",
        old_acc_ncm, novel_acc_ncm, old_acc_ncm, novel_acc_ncm,
        float((d_old < tau).mean()),
        float((d_nov < tau).mean()),
        float((d_u[~is_cal] >= tau).mean()),
        novel_acc_given_accept=(acc(p_nov[d_nov < tau], data["E0"]["novel"]["targets"][d_nov < tau])
                                if (d_nov < tau).any() else None),
        note=f"NCM 65 proto (60 anchors + 5 support means); "
             f"tau=devcal unk2 q05={tau:.4f} (cal FA={fa_cal:.4f}, eval n={int((~is_cal).sum())})")

    # ---- write outputs ----
    out_csv = Path(args_cli.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "n_old": int(data["E0"]["old"]["targets"].shape[0]),
        "n_novel": int(data["E0"]["novel"]["targets"].shape[0]),
        "n_unk2": int(data["E0"]["unk2"]["targets"].shape[0]),
        "ncm_tau": tau, "ncm_fa_cal": fa_cal,
        "wall_s": round(time.time() - t_start, 1),
    }
    out_json = Path(args_cli.out_json) if args_cli.out_json else out_csv.with_suffix(".summary.json")
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
