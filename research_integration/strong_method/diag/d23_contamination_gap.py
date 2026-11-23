"""d23 contamination gap (CPU, existing 5080 outputs only; descriptive, no protocol gate).

Gap = known-sample ACC in the closed-set stream (no unknowns) minus known ACC in the open-set Places365 stream,
same machine (5080), same seed (1), same 15 IN-C domains, same 4992 known images per domain.
Sources (both committed by the 5080):
  closed: research_integration/port_5080/CLOSED_REPORT.txt (per-domain ACC, A0/PO_LR/_ALL, seeds 1-3)
  open:   research_integration/strong_method/SM11_REPORT.json (PO_LR per-domain ACC; DOCO+P1 = A0 mean only)
Confound (recorded, not removable here): the open stream has 156 mixed batches (~32 knowns each) vs 78 all-known
batches closed, so the gap mixes unknown contamination with a different number of adaptation steps / batch composition.
  python -B research_integration/strong_method/diag/d23_contamination_gap.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[3]
closed = json.loads((R / "research_integration/port_5080/CLOSED_REPORT.txt").read_text(encoding="utf-8"))
sm11 = json.loads((R / "research_integration/strong_method/SM11_REPORT.json").read_text(encoding="utf-8"))
assert closed["domains"] == sm11["domains"]
doms = closed["domains"]
mean = lambda v: sum(v) / len(v)
out = {"domains": doms, "note": __doc__.strip().splitlines()[0]}

c_po = closed["acc"]["PO_LR_s1"]; o_po = sm11["PO_LR_acc"]
gap_po = [c - o for c, o in zip(c_po, o_po)]
out["PO_LR_s1"] = {"closed_mean": mean(c_po), "open_mean": mean(o_po), "gap_mean": mean(gap_po),
                   "gap_per_domain": gap_po, "domains_closed_better": sum(g > 0 for g in gap_po),
                   "gap_min": min(gap_po), "gap_max": max(gap_po)}
c_a0 = closed["acc"]["A0_s1"]; o_a0 = sm11["VRDD_ref_paired"]["DOCO_entropy"][0]
out["A0_s1_mean_only"] = {"closed_mean": mean(c_a0), "open_mean": o_a0, "gap_mean": mean(c_a0) - o_a0}
out["closed_means_3seed"] = {k: mean(v) for k, v in closed["acc"].items()}
out["closed_PO_LR_minus_A0_s1"] = mean(c_po) - mean(c_a0)
out["open_PO_LR_minus_A0_s1"] = mean(o_po) - o_a0
# seed-spread reference: closed A0 seed-to-seed range of the mean
a0s = [mean(closed["acc"][f"A0_s{s}"]) for s in (1, 2, 3)]
out["closed_A0_seed_means"] = a0s

p = R / "research_integration/strong_method/logs/d23_contamination_gap.json"
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("PO_LR s1: closed %.2f open %.2f gap %+.2f (closed better %d/15, min %+.2f max %+.2f)" % (
    out["PO_LR_s1"]["closed_mean"], out["PO_LR_s1"]["open_mean"], out["PO_LR_s1"]["gap_mean"],
    out["PO_LR_s1"]["domains_closed_better"], out["PO_LR_s1"]["gap_min"], out["PO_LR_s1"]["gap_max"]))
print("A0 s1 (mean only): closed %.2f open %.2f gap %+.2f" % (out["A0_s1_mean_only"]["closed_mean"], o_a0, out["A0_s1_mean_only"]["gap_mean"]))
print("PO_LR-A0: closed %+.2f open %+.2f" % (out["closed_PO_LR_minus_A0_s1"], out["open_PO_LR_minus_A0_s1"]))
print("closed A0 seed means", ["%.2f" % x for x in a0s])
for d, g in zip(doms, gap_po):
    print("  %-22s %+.2f" % (d, g))
