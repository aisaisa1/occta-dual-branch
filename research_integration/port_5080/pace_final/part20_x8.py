"""PART 20 X8 (CPU, analysis rows): K2 diagonal (default) vs full-covariance recolouring (FC) and its diagonal control
(FCDIAG) on F (PO_LR) and on PACE full. FC / FCDIAG = sm15_fcs_analyze.EMAFC / EMADiag with the same 30k source file
(sha256 checked), applied as in SM15 to the reconstructed feature of the K2 output; as in SM15 the FC output is the unknown
score (energy), the class prediction stays K2(F) (ViT-only) or the PACE fusion class (PACE). The PACE system is unchanged.
Benchmarks IN-C, LAION-C int 3, LAION-C int 1; seeds 1-3. Cost: CPU ms per batch of each estimator (1 thread).
  python -B -m research_integration.port_5080.pace_final.part20_x8
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from research_integration.port_5080.pace_final import part20_k2x as X
from research_integration.strong_method import sm15_fcs_analyze as FCS

OUT = X.MIR / "24_fc_analysis"
ARMS = ("K2-diag", "FC", "FCDIAG")


def worker(job):
    bn, st, sd = job
    h, mu_t, Ct_half, sd_t = FCS.source()
    assert h == FCS.SRC_SHA
    k = {s: X.K2X() for s in ("vit", "pace")}
    fc = {s: FCS.EMAFC(Ct_half, mu_t) for s in ("vit", "pace")}; fdg = {s: FCS.EMADiag(sd_t, mu_t) for s in ("vit", "pace")}
    Z = {a: (X.RunningZ(), X.RunningZ()) for a in ARMS}
    rows, ms = [], {"K2": [], "FC": [], "FCDIAG": []}
    for di, kk in enumerate(X.keys(bn)):
        d = X.load(bn, st, sd, kk, ("L1", "Ld"))
        y = d["y"]; f = X.feat(d["L1"]); nb = len(y) // 64
        t = time.perf_counter(); Kv = X.to_logit(k["vit"](f)); ms["K2"].append(1000 * (time.perf_counter() - t) / nb)
        Kp = X.to_logit(k["pace"](f))
        fk = X.feat(Kv)
        t = time.perf_counter(); sFC = X.lse(X.to_logit(fc["vit"](fk))); ms["FC"].append(1000 * (time.perf_counter() - t) / nb)
        t = time.perf_counter(); sDG = X.lse(X.to_logit(fdg["vit"](fk))); ms["FCDIAG"].append(1000 * (time.perf_counter() - t) / nb)
        fkp = X.feat(Kp)
        sFCp = X.lse(X.to_logit(fc["pace"](fkp))); sDGp = X.lse(X.to_logit(fdg["pace"](fkp)))
        clsV = X.logsm(Kv); clsP = (X.logsm(Kp) + X.logsm(d["Ld"])) / 2; ed = X.lse(d["Ld"])
        base = {"benchmark": bn, "stream": st, "group": X.group(st), "seed": sd, "domain_index": di, "domain": kk[3:]}
        for a, sv, sp in (("K2-diag", X.lse(Kv), X.lse(Kp)), ("FC", sFC, sFCp), ("FCDIAG", sDG, sDGp)):
            rows.append({**base, "system": "F", "arm": a, **X.met(clsV, sv, y)})
            rows.append({**base, "system": "PACE", "arm": a, **X.met(clsP, Z[a][0](sp) + Z[a][1](ed), y)})
    return rows, {kk: float(np.mean(v)) for kk, v in ms.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(bn, st, sd) for bn in ("imagenet_c", "laion_c", "laion_c_i1") for st in X.ST for sd in (1, 2, 3)]
    rows, cost = [], []
    with ProcessPoolExecutor(8) as ex:
        for (rr, c), j in zip(ex.map(worker, jobs), jobs):
            rows += rr; cost.append({"benchmark": j[0], "stream": j[1], "seed": j[2], **{f"ms_per_batch_{k}": v for k, v in c.items()}})
    X.wcsv(OUT / "X8_per_domain.csv", rows); X.wcsv(OUT / "X8_cost.csv", cost)
    U = {}
    for r in rows:
        U.setdefault((r["benchmark"], r["system"], r["arm"], r["stream"], r["seed"]), []).append(r)
    summ = []
    L = ["# X8: K2-diag vs FC vs FCDIAG (baris analisis; sistem PACE di naskah tidak berubah)", "",
         f"Sumber FC: `{FCS.SRC.name}` sha256 {FCS.SRC_SHA[:12]}… (diperiksa di setiap worker). Skor = energi keluaran FC; kelas = K2(F) / fusi PACE.", ""]
    for bn in ("imagenet_c", "laion_c", "laion_c_i1"):
        conf = X.CONF[bn]
        for g, sts in (("all", conf), ("near", [s for s in conf if s in X.NEAR]), ("far", [s for s in conf if s in X.FAR])):
            L += [f"## {bn} — {g}", "", "| sistem | arm | ACC | AUROC | H | Δ vs K2-diag AUROC [CI] menang | ΔH [CI] menang |", "|---|---|---|---|---|---|---|"]
            for sysn in ("F", "PACE"):
                for a in ARMS:
                    rec = {"benchmark": bn, "group": g, "system": sysn, "arm": a}
                    for m in ("acc", "auroc", "h"):
                        rec[m] = float(np.mean([np.mean([q[m] for q in U[(bn, sysn, a, s, sd)]]) for s in sts for sd in (1, 2, 3)]))
                    cells = ["–", "–"]
                    if a != "K2-diag":
                        for i, m in enumerate(("auroc", "h")):
                            cl = {s: [np.mean([q[m] for q in U[(bn, sysn, a, s, sd)]]) - np.mean([q[m] for q in U[(bn, sysn, "K2-diag", s, sd)]]) for sd in (1, 2, 3)] for s in sts}
                            b = X.boot(cl); rec.update({f"d{m}": b["mean"], f"d{m}_lo": b["ci_lo"], f"d{m}_hi": b["ci_hi"], f"d{m}_wins": b["wins"], "n_units": b["n_units"]})
                            cells[i] = f"{X.fmt(b)} {b['wins']}/{b['n_units']}"
                    summ.append(rec)
                    L.append(f"| {sysn} | {a} | {rec['acc']:.2f} | {rec['auroc']:.2f} | {rec['h']:.2f} | {cells[0]} | {cells[1]} |")
            L.append("")
    X.wcsv(OUT / "X8_summary.csv", summ)
    c = {k: float(np.mean([r[k] for r in cost])) for k in cost[0] if k.startswith("ms_")}
    L += ["## Biaya CPU per batch 64 (rata-rata semua stream-seed; proses worker 1 thread BLAS)", "",
          "| estimator | ms / batch |", "|---|---|"] + [f"| {k.replace('ms_per_batch_', '')} | {v:.2f} |" for k, v in c.items()]
    L += ["", "X8-R1 (deskriptif): tanda efek FC − diag per near/far dilaporkan di tabel di atas."]
    (OUT / "TABLE_X8.md").write_text("\n".join(L) + "\n")
    (OUT / "X8_meta.json").write_text(json.dumps({"src_sha256": FCS.SRC_SHA, "cost_ms_per_batch": c, "commit": X.git_head()}, indent=1))
    print("X8 done", c)


if __name__ == "__main__":
    main()
