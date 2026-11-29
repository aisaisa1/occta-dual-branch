"""E8 B2 (TRIADE budget-limited, matched wall clock; frozen_config.yaml E8 B2 / B2_rate) evaluation from stored logits.
Arms (pace_final/run_sm_e8b2.py): PO_LR_B2C (class trajectory, refines on b % P == 0), PO_LR_B2S_ALL (score, b % P == P // 2).
Gates: batch 0 (logits, routing) == P1 cache for PO_LR_B2C and == native PO_LR_ALL for PO_LR_B2S_ALL (as amendment E8-G1);
15/15 domains COMPLETE. Systems as e8_b1.py: TRIADE-B2, TRIADE-B2+K2, M6-B2, M7-B2 vs M5 (PACE+DINO) and native M7, seed 1.
Also writes the calibration table (08_efficiency/e8_b2_calibration.csv) from the idle-GPU calibration runs.
  python -B -m research_integration.port_5080.pace_final.e8_b2
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from research_integration.port_5080 import tables_part2 as T2
from research_integration.dual_backbone.final_system import RunningZ, logsm, lse
from research_integration.port_5080.pace_final.posthoc import K2G, feat, metr, to_logit, load
from research_integration.port_5080.pace_final.analysis import boot, wcsv, wjson, EXP, REPO

ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CONF = ST[1:]
MIR = REPO / "research_integration/port_5080/PACE_FINAL/08_efficiency"
CAL = EXP / "08_efficiency/work_b2cal/DOCO_SM/runs/main/places365"
DINO_S = 61.09066391550408  # B0 idle-GPU DINOv2-L s/domain (branch_efficiency.csv)


def calibration():
    rows = []
    for arm in ("PO_LR", "PO_LR_B2N", "PO_LR_ALL", "PO_LR_B2N_ALL"):
        for d in sorted((CAL / arm).glob("*/metrics.json")):
            m = json.loads(d.read_text())
            rows.append({"arm": arm, "domain": d.parent.name, "runtime_s": m["runtime_s"], "peak_reserved_gib": m["peak_reserved_gib"]})
    t = {a: float(np.mean([r["runtime_s"] for r in rows if r["arm"] == a])) for a in ("PO_LR", "PO_LR_B2N", "PO_LR_ALL", "PO_LR_B2N_ALL")}
    pace = t["PO_LR"] + DINO_S
    p = (pace - t["PO_LR_B2N"] - t["PO_LR_B2N_ALL"]) / ((t["PO_LR"] - t["PO_LR_B2N"]) + (t["PO_LR_ALL"] - t["PO_LR_B2N_ALL"]))
    return rows, t, pace, p


def gate(b, st):
    out = {}
    r = np.load(next((b["p1"] / st / "domains").glob("00_*")) / "samples.npz")
    ra = np.load(next((b["runs"] / "main" / st / "PO_LR_ALL").glob("00_*")) / "outputs.npz")
    for arm in ("PO_LR_B2C", "PO_LR_B2S_ALL"):
        d = b["runs"] / "main" / st / arm
        z = np.load(next(d.glob("00_*")) / "outputs.npz")
        if arm.endswith("_ALL"):
            eq = bool(np.array_equal(z["logits"][:64], ra["logits"][:64]) and np.array_equal(z["used"][:64], ra["used"][:64]))
        else:
            eq = bool(np.array_equal(z["logits"][:64], r["logits"][:64].astype(z["logits"].dtype))
                      and np.array_equal(z["used"][:64], r["native_routing_mask"].astype(bool)[:64]))
        comp = sum((x / "COMPLETE.json").is_file() for x in d.iterdir() if x.is_dir())
        times = [json.loads(m.read_text())["runtime_s"] for m in d.glob("*/metrics.json")]
        out[arm] = {"batch0_equal_ref": eq, "complete_domains": comp, "mean_runtime_s_any_gpu_state": float(np.mean(times))}
    return out


def main():
    crow, t, pace, p = calibration()
    wcsv(EXP / "08_efficiency/e8_b2_calibration.csv", crow + [{"arm": f"mean {k}", "runtime_s": v} for k, v in t.items()]
         + [{"arm": "PACE = PO_LR + DINOv2-L (B0)", "runtime_s": pace}, {"arm": "refine rate p (each trajectory)", "runtime_s": p}])
    b = T2.BENCH["imagenet_c"]
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    gates, rows = {}, []
    for st in ST:
        gates[st] = gate(b, st)
        k1, kb1, kb2 = K2G(), K2G(), K2G()
        k2 = K2G()
        Z = {}

        def z(n, s):
            Z.setdefault(n, RunningZ())
            return Z[n](s)
        for i, k in enumerate(keys):
            d = load("imagenet_c", st, 1, k)
            y, kn = d["y"], d["y"] >= 0
            e = T2.load_run(b, st, 1, "PO_LR_B2C", k); o = T2.load_run(b, st, 1, "PO_LR_B2S_ALL", k)
            assert np.array_equal(e["labels"], y) and np.array_equal(o["labels"], y), (st, k)
            Le, Lo = e["logits"].astype(np.float32), o["logits"].astype(np.float32)
            K1, K2a = to_logit(k1(feat(d["L1"]))), to_logit(k2(feat(d["L2"])))
            Ke, Ko = to_logit(kb1(feat(Le))), to_logit(kb2(feat(Lo)))
            lpd, ed = logsm(d["Ld"]), lse(d["Ld"])
            sysd = {
                "TRIADE-B2": (logsm(Le), lse(Lo)),
                "TRIADE-B2+K2": (logsm(Ke), lse(Ko)),
                "M6-B2 (TRIADE-B2+DINO)": ((logsm(Le) + lpd) / 2, z("m6v", lse(Lo)) + z("m6d", ed)),
                "M7-B2 (TRIADE-B2+K2+DINO)": ((logsm(Ke) + lpd) / 2, z("m7v", lse(Ko)) + z("m7d", ed)),
                "M5 (PACE+DINO)": ((logsm(K1) + lpd) / 2, z("m5v", lse(K1)) + z("m5d", ed)),
                "M7 (TRIADE+K2+DINO, native)": ((logsm(K1) + lpd) / 2, z("m7nv", lse(K2a)) + z("m7nd", ed)),
            }
            for name, (c, s) in sysd.items():
                rows.append({"stream": st, "domain_index": i, "domain": k, "system": name, "seed": 1, **metr(c, s, y, kn)})
    wcsv(EXP / "08_efficiency/e8_b2_per_domain.csv", rows)
    names = list(dict.fromkeys(r["system"] for r in rows))
    summ = []
    for sts, tag in ((CONF, "confirmatory5"), (ST, "all6")):
        for n in names:
            summ.append({"streams": tag, "system": n, **{m.upper(): float(np.mean([r[m] for r in rows if r["system"] == n and r["stream"] in sts]))
                                                         for m in ("acc", "auroc", "h")}})
        for a, c in (("M5 (PACE+DINO)", "M7-B2 (TRIADE-B2+K2+DINO)"), ("M7-B2 (TRIADE-B2+K2+DINO)", "M7 (TRIADE+K2+DINO, native)")):
            for m in ("acc", "auroc", "h"):
                units = {st: [float(np.mean([r[m] for r in rows if r["system"] == a and r["stream"] == st]))
                              - float(np.mean([r[m] for r in rows if r["system"] == c and r["stream"] == st]))] for st in sts}
                summ.append({"streams": tag, "system": f"{a} - {c}", "metric": m.upper(), **boot(units), "note": "seed 1 only, cluster = stream"})
    wcsv(EXP / "08_efficiency/e8_b2_summary.csv", summ)
    ok = all(v["batch0_equal_ref"] and v["complete_domains"] == 15 for g in gates.values() for v in g.values())
    wjson(EXP / "08_efficiency/e8_b2_gates.json", {"pass": ok, "gates": gates, "calibration": {"t": t, "pace_s": pace, "p": p}})
    MIR.mkdir(parents=True, exist_ok=True)
    for f in ("e8_b2_per_domain.csv", "e8_b2_summary.csv", "e8_b2_calibration.csv"):
        shutil.copy(EXP / "08_efficiency" / f, MIR / f)
    print(json.dumps({"gates_pass": ok}))
    for r in summ:
        if "metric" not in r:
            print(r["streams"], r["system"], round(r["ACC"], 2), round(r["AUROC"], 2), round(r["H"], 2))
        elif r["metric"] == "H":
            print(r["streams"], r["system"], "dH", round(r["mean"], 2), [round(r["ci_lo"], 2), round(r["ci_hi"], 2)])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--calibration"]:
        rows, t, pace, p = calibration()
        print(json.dumps({"t": t, "pace_s": pace, "p": p, "n_rows": len(rows)}, indent=1))
    else:
        main()
