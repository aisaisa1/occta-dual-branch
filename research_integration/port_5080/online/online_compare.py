"""PART 11 A2: compare the online run (tag p11_online, pace_online.py) with the replay (CPU, read-only).

Replay = exactly tables_part2.stream_seed for PACE full (S2 = A111 = F+K2+DINOv2) on Textures seed 1: K2 on the whole
stored fp16 PO_LR domain array (state carried over the stream), LOGP class, RunningZ(lse K1) + RunningZ(lse D) score,
D = cached DINOv2 fp16 logits (batch 128). Replay parity gate: replay ACC/AUROC/H per domain == 01_main M5 rows (1e-9).

Reading of the PREREG_ONLINE §6 criteria, fixed in this file before any online number was looked at:
  ON-R  every domain: max|dK1| <= 1e-5 (ViT+K2 logits, float64), max|dS| <= 1e-5, fused argmax 100 %.
        Exception (PREREG §6, approved): if DINOv2 batch-64 logits differ from the cache after fp16 rounding (G1), S and
        argmax may differ; then a domain passes if max|dK1| <= 1e-5 still holds, |dACC|, |dAUROC|, |dH| <= 0.01 pp and
        argmax >= 99.99 %, and the per-domain DINOv2 difference is <= 1 fp16 ulp.
  ON-N  fused argmax agreement >= 99.9 % over all samples of the stream (per-domain minimum also reported);
        |stream mean(online) - stream mean(replay)| <= 0.05 pp for ACC, AUROC and H (mean |d| also reported);
        no domain with |dH| > 0.15 pp.
G0 = domain 0 online PO_LR logits after fp16 bitwise equal to the stored outputs.npz (also reported for every domain).
G2 = no NaN/Inf, 9984 samples and equal labels per domain, harness sample_id_sha256 check passed (run_state events).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from research_integration.dual_backbone.final_system import RunningZ, hm, logsm, lse  # noqa: E402
from research_integration.strong_method.diag.final_tables_k2 import K2  # noqa: E402

RUNS = Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_SM" / "runs"
DINO = Path(os.environ["DB0_OUT"]) / "dinov2_l14_lc" / "textures"
P1 = Path(os.environ["VRDD_P1_ROOT"]) / "textures" / "domains"
OUT = REPO / "research_integration/port_5080/PACE_FINAL/13_online"
CORR = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur", "motion_blur", "zoom_blur", "snow",
        "frost", "fog", "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression"]
M5 = {r["corruption"]: r for r in csv.DictReader(open(OUT.parent / "01_main/main_results_per_domain.csv"))
      if r["benchmark"] == "imagenet_c" and r["ood"] == "textures" and r["seed"] == "1" and r["arm"] == "M5"}


def metrics(cls_pred, score, y):
    kn = y >= 0
    a = 100 * float((cls_pred[kn] == y[kn]).mean()); u = 100 * float(roc_auc_score(kn, score))
    return a, u, 100 * hm(a / 100, u / 100)


def first_batch(diff_rows, tol):
    idx = np.nonzero(diff_rows > tol)[0]
    return int(idx[0] // 64) if len(idx) else ""


def main():
    k_rep = K2(); z_rep = (RunningZ(), RunningZ())
    rows = []
    for i, c in enumerate(CORR):
        k = f"{i:02d}_{c}"
        od = RUNS / "p11_online/textures/PO_LR" / k
        rep = np.load(RUNS / "main/textures/PO_LR" / k / "outputs.npz")
        Lrep, y = rep["logits"], rep["labels"]
        zd = np.load(DINO / f"{k}.npz"); Ldc = zd["logits"]
        assert np.array_equal(zd["labels"], y)
        K1rep = k_rep(Lrep); Srep = z_rep[0](lse(K1rep)) + z_rep[1](lse(Ldc))
        cls_rep = ((logsm(K1rep) + logsm(Ldc)) / 2).argmax(1)
        mrep = metrics(cls_rep, Srep, y)
        pm = M5[c]; par = max(abs(mrep[0] - float(pm["ACC"])), abs(mrep[1] - float(pm["AUROC"])), abs(mrep[2] - float(pm["H"])))
        if not (od / "online_info.json").is_file():
            rows.append({"domain": k, "status": "MISSING"}); continue
        on = np.load(od / "online.npz"); K1r = np.load(od / "K1r_f64.npy")
        hz = np.load(od / "outputs.npz"); yo = hz["labels"]
        st = json.loads((od / "run_state.json").read_text())
        sid_ok = any(isinstance(e, dict) and "image_root" in e and e["image_root"].get("sample_id_sha256") for e in st["events"])
        finite = all(np.isfinite(on[a]).all() for a in ("Lv32", "K1n", "Ld32", "Sr", "Sn")) and np.isfinite(K1r).all()
        g2 = bool(finite and len(yo) == 9984 and np.array_equal(yo, y) and sid_ok)
        vit_bitwise = bool(np.array_equal(hz["logits"], Lrep)) and bool(np.array_equal(on["Lv32"].astype(np.float16), Lrep))
        Ld32 = on["Ld32"]; Ld16 = Ld32.astype(np.float16)
        d_d32 = float(np.abs(Ld32 - Ldc.astype(np.float32)).max()); n16 = int((Ld16 != Ldc).sum())
        ia = Ld16.view(np.int16).astype(np.int32); ib = Ldc.view(np.int16).astype(np.int32)
        ia = np.where(ia < 0, -32768 - ia, ia); ib = np.where(ib < 0, -32768 - ib, ib)
        du = np.abs(ia - ib); big = np.abs(Ldc.astype(np.float32)) >= 1
        gt1 = du > 1
        r = {"domain": k, "status": "OK", "G0_vit_fp16_bitwise": vit_bitwise, "G2": g2,
             "replay_vs_M5_maxabs_pp": par,
             "G1_dino_maxabs_fp32": d_d32, "G1_dino_fp16_diff_elems": n16, "G1_dino_max_ulp16": int(du.max()),
             "G1_dino_elems_gt1ulp": int(gt1.sum()), "G1_dino_samples_gt1ulp": int(gt1.any(1).sum()),
             "G1_first_batch_gt1ulp": int(np.nonzero(gt1.any(1))[0][0] // 64) if gt1.any() else "",
             "G1_dino_max_ulp16_abs_ge1": int(du[big].max()) if big.any() else 0,
             "G1_dino_maxabs_fp16_vs_fp16": float(np.abs(Ld16.astype(np.float32) - Ldc.astype(np.float32)).max())}
        for mode, K1, S, clsp in (("ON-R", K1r, on["Sr"], on["cls_r"]), ("ON-N", on["K1n"].astype(np.float64), on["Sn"], on["cls_n"])):
            dK = np.abs(K1 - K1rep).max(1); dS = np.abs(S - Srep)
            mo = metrics(clsp.astype(np.int64), S, y)
            r.update({f"{mode}|max_dK1": float(dK.max()), f"{mode}|max_dS": float(dS.max()),
                      f"{mode}|first_batch_dK1>1e-5": first_batch(dK, 1e-5), f"{mode}|first_batch_dS>1e-5": first_batch(dS, 1e-5),
                      f"{mode}|argmax_agree_pct": 100 * float((clsp == cls_rep).mean()),
                      f"{mode}|ACC": mo[0], f"{mode}|AUROC": mo[1], f"{mode}|H": mo[2],
                      f"{mode}|dACC_pp": mo[0] - mrep[0], f"{mode}|dAUROC_pp": mo[1] - mrep[1], f"{mode}|dH_pp": mo[2] - mrep[2]})
        r.update({"replay|ACC": mrep[0], "replay|AUROC": mrep[1], "replay|H": mrep[2]})
        rows.append(r)
    ok = [r for r in rows if r["status"] == "OK"]
    keys = sorted({k for r in ok for k in r}, key=lambda s: (0 if s in ("domain", "status") else 1, s))
    with open(OUT / "online_vs_replay_per_domain.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    v = {"n_domains_ok": len(ok), "missing": [r["domain"] for r in rows if r["status"] != "OK"]}
    if ok:
        g = lambda key: np.array([r[key] for r in ok], dtype=float)  # noqa: E731
        v["G0_domain0"] = bool(ok[0]["domain"].startswith("00") and ok[0]["G0_vit_fp16_bitwise"])
        v["vit_fp16_bitwise_all_domains"] = bool(all(r["G0_vit_fp16_bitwise"] for r in ok))
        v["G2_all"] = bool(all(r["G2"] for r in ok))
        v["replay_parity_vs_M5_max_pp"] = float(g("replay_vs_M5_maxabs_pp").max())
        v["G1_domain0"] = {"max_abs_fp32": ok[0]["G1_dino_maxabs_fp32"], "fp16_diff_elems": ok[0]["G1_dino_fp16_diff_elems"],
                           "max_ulp16": ok[0]["G1_dino_max_ulp16"]}
        v["dino_max_ulp16_all"] = int(g("G1_dino_max_ulp16").max())
        v["dino_elems_gt1ulp_all"] = int(g("G1_dino_elems_gt1ulp").sum())
        v["dino_total_elems"] = int(len(ok) * 9984 * 1000)
        v["dino_max_ulp16_abs_ge1_all"] = int(g("G1_dino_max_ulp16_abs_ge1").max())
        v["dino_first_gt1ulp"] = next(({"domain": r["domain"], "batch": r["G1_first_batch_gt1ulp"]} for r in ok
                                       if r["G1_first_batch_gt1ulp"] != ""), None)
        v["ON-R_first_dS_gt_1e-5"] = next(({"domain": r["domain"], "batch": r["ON-R|first_batch_dS>1e-5"]} for r in ok
                                           if r["ON-R|first_batch_dS>1e-5"] != ""), None)
        strict, exc = [], []
        for r in ok:
            k_ok = r["ON-R|max_dK1"] <= 1e-5
            strict.append(k_ok and r["ON-R|max_dS"] <= 1e-5 and r["ON-R|argmax_agree_pct"] == 100.0)
            exc.append(k_ok and r["G1_dino_max_ulp16"] <= 1 and max(abs(r["ON-R|dACC_pp"]), abs(r["ON-R|dAUROC_pp"]), abs(r["ON-R|dH_pp"])) <= 0.01
                       and r["ON-R|argmax_agree_pct"] >= 99.99)
        v["ON-R"] = {"max_dK1": float(g("ON-R|max_dK1").max()), "max_dS": float(g("ON-R|max_dS").max()),
                     "min_argmax_pct": float(g("ON-R|argmax_agree_pct").min()),
                     "max_abs_dACC_dAUROC_dH_pp": [float(np.abs(g(f"ON-R|{m}")).max()) for m in ("dACC_pp", "dAUROC_pp", "dH_pp")],
                     "domains_strict_pass": int(sum(strict)), "domains_pass_with_exception": int(sum(s or e for s, e in zip(strict, exc))),
                     "pass": bool(len(ok) == 15 and all(s or e for s, e in zip(strict, exc)) and v["G0_domain0"] and v["G2_all"]),
                     "exception_used": bool(not all(strict))}
        n_agree = sum(r["ON-N|argmax_agree_pct"] for r in ok) / len(ok)
        sm = {m: float(g(f"ON-N|{m}").mean() - g(f"replay|{m}").mean()) for m in ("ACC", "AUROC", "H")}
        v["ON-N"] = {"max_dK1": float(g("ON-N|max_dK1").max()), "max_dS": float(g("ON-N|max_dS").max()),
                     "argmax_agree_pct_stream": n_agree, "argmax_agree_pct_min_domain": float(g("ON-N|argmax_agree_pct").min()),
                     "stream_mean_diff_pp": sm,
                     "mean_abs_domain_diff_pp": {m: float(np.abs(g(f"ON-N|d{m}_pp")).mean()) for m in ("ACC", "AUROC", "H")},
                     "max_abs_domain_dH_pp": float(np.abs(g("ON-N|dH_pp")).max()),
                     "pass": bool(len(ok) == 15 and n_agree >= 99.9 and all(abs(x) <= 0.05 for x in sm.values())
                                  and float(np.abs(g("ON-N|dH_pp")).max()) <= 0.15)}
        v["stream_means"] = {m: {"replay": float(g(f"replay|{m}").mean()), "ON-R": float(g(f"ON-R|{m}").mean()),
                                 "ON-N": float(g(f"ON-N|{m}").mean())} for m in ("ACC", "AUROC", "H")}
    (OUT / "online_verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
