"""E8 B1 (budget-limited TRIADE, matched backward; frozen_config.yaml E8): evaluation from stored logits.
Arms (strong_method/run_e8.py): PO_LR_B1E (class trajectory, refines on even batches), PO_LR_B1O_ALL (score trajectory, odd
batches). Gates (amendment E8-G1): batch 0 (logits, routing) == P1 cache for PO_LR_B1E and == native PO_LR_ALL for PO_LR_B1O_ALL
(an _ALL arm admits every sample from batch 0, so it never equals the P1 cache); 15/15 domains COMPLETE (the harness refine-count
gate expects 0 calls on skipped batches and 1 otherwise).
Systems (IN-C, seed 1, same formulas as posthoc.py E1): TRIADE-B1 (class logsm B1E, score lse B1O_ALL), TRIADE-B1+K2,
M6-B1 (+DINO), M7-B1 (+K2+DINO, = M7 recipe). Compared with M5 (PACE+DINO) and M7 (native TRIADE+K2+DINO) of seed 1.
Writes EXP/08_efficiency/e8_b1_per_domain.csv, e8_b1_summary.csv, e8_b1_gates.json (+ mirror).
  python -B -m research_integration.port_5080.pace_final.e8_b1
"""
from __future__ import annotations

import json
import os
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


def gate(b, st):
    out = {}
    p1 = next((b["p1"] / st / "domains").glob("00_*")) / "samples.npz"
    r = np.load(p1)
    ra = np.load(next((b["runs"] / "main" / st / "PO_LR_ALL").glob("00_*")) / "outputs.npz")
    for arm in ("PO_LR_B1E", "PO_LR_B1O_ALL"):
        d = b["runs"] / "main" / st / arm
        z = np.load(next(d.glob("00_*")) / "outputs.npz")
        if arm.endswith("_ALL"):  # admits every sample from batch 0 on: reference = native PO_LR_ALL batch 0 (amendment E8-G1)
            eq = bool(np.array_equal(z["logits"][:64], ra["logits"][:64]) and np.array_equal(z["used"][:64], ra["used"][:64]))
        else:
            eq = bool(np.array_equal(z["logits"][:64], r["logits"][:64].astype(z["logits"].dtype))
                      and np.array_equal(z["used"][:64], r["native_routing_mask"].astype(bool)[:64]))
        comp = sum((x / "COMPLETE.json").is_file() for x in d.iterdir() if x.is_dir())
        out[arm] = {"batch0_equal_P1": eq, "complete_domains": comp}
    return out


def main():
    b = T2.BENCH["imagenet_c"]
    keys = [f"{i:02d}_{c}" for i, c in enumerate(b["corr"])]
    gates, rows = {}, []
    for st in ST:
        gates[st] = gate(b, st)
        k1, k2, kb1, kb2 = K2G(), K2G(), K2G(), K2G()
        Z = {}

        def z(n, s):
            Z.setdefault(n, RunningZ())
            return Z[n](s)
        for i, k in enumerate(keys):
            d = load("imagenet_c", st, 1, k)
            y, kn = d["y"], d["y"] >= 0
            e = T2.load_run(b, st, 1, "PO_LR_B1E", k); o = T2.load_run(b, st, 1, "PO_LR_B1O_ALL", k)
            assert np.array_equal(e["labels"], y) and np.array_equal(o["labels"], y), (st, k)
            Le, Lo = e["logits"].astype(np.float32), o["logits"].astype(np.float32)
            K1, K2a = to_logit(k1(feat(d["L1"]))), to_logit(k2(feat(d["L2"])))
            Ke, Ko = to_logit(kb1(feat(Le))), to_logit(kb2(feat(Lo)))
            lpd, ed = logsm(d["Ld"]), lse(d["Ld"])
            sysd = {
                "TRIADE-B1": (logsm(Le), lse(Lo)),
                "TRIADE-B1+K2": (logsm(Ke), lse(Ko)),
                "M6-B1 (TRIADE-B1+DINO)": ((logsm(Le) + lpd) / 2, z("m6v", lse(Lo)) + z("m6d", ed)),
                "M7-B1 (TRIADE-B1+K2+DINO)": ((logsm(Ke) + lpd) / 2, z("m7v", lse(Ko)) + z("m7d", ed)),
                "M5 (PACE+DINO)": ((logsm(K1) + lpd) / 2, z("m5v", lse(K1)) + z("m5d", ed)),
                "M7 (TRIADE+K2+DINO, native)": ((logsm(K1) + lpd) / 2, z("m7nv", lse(K2a)) + z("m7nd", ed)),
            }
            for name, (c, s) in sysd.items():
                rows.append({"stream": st, "domain_index": i, "domain": k, "system": name, "seed": 1, **metr(c, s, y, kn)})
    wcsv(EXP / "08_efficiency/e8_b1_per_domain.csv", rows)
    names = list(dict.fromkeys(r["system"] for r in rows))
    summ = []
    for sts, tag in ((CONF, "confirmatory5"), (ST, "all6")):
        for n in names:
            summ.append({"streams": tag, "system": n, **{m.upper(): float(np.mean([r[m] for r in rows if r["system"] == n and r["stream"] in sts]))
                                                         for m in ("acc", "auroc", "h")}})
        for a, c in (("M5 (PACE+DINO)", "M7-B1 (TRIADE-B1+K2+DINO)"), ("M7-B1 (TRIADE-B1+K2+DINO)", "M7 (TRIADE+K2+DINO, native)")):
            for m in ("acc", "auroc", "h"):
                units = {st: [float(np.mean([r[m] for r in rows if r["system"] == a and r["stream"] == st]))
                              - float(np.mean([r[m] for r in rows if r["system"] == c and r["stream"] == st]))] for st in sts}
                summ.append({"streams": tag, "system": f"{a} - {c}", "metric": m.upper(), **boot(units), "note": "seed 1 only, cluster = stream"})
    wcsv(EXP / "08_efficiency/e8_b1_summary.csv", summ)
    ok = all(v["batch0_equal_P1"] and v["complete_domains"] == 15 for g in gates.values() for v in g.values())
    wjson(EXP / "08_efficiency/e8_b1_gates.json", {"pass": ok, "gates": gates})
    MIR.mkdir(parents=True, exist_ok=True)
    for f in ("e8_b1_per_domain.csv", "e8_b1_summary.csv", "e8_b1_gates.json"):
        shutil.copy(EXP / "08_efficiency" / f, MIR / f)
    print(json.dumps({"gates_pass": ok}))
    for r in summ:
        if "metric" not in r:
            print(r["streams"], r["system"], round(r["ACC"], 2), round(r["AUROC"], 2), round(r["H"], 2))
        elif r["metric"] == "H":
            print(r["streams"], r["system"], "dH", round(r["mean"], 2), [round(r["ci_lo"], 2), round(r["ci_hi"], 2)])


if __name__ == "__main__":
    main()
