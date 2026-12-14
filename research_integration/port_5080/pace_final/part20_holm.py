"""PART 20: Holm step-down (alpha 0.05) over the 7 pre-registered confirmatory tests (PREREG C.1) -> 20_part20/HOLM.json/.md."""
import json

from research_integration.port_5080.pace_final import part20_k2x as X

D = X.MIR


def J(p):
    return json.loads((D / p).read_text())


x1, x3 = J("20_part20/X1_rules.json"), J("20_part20/X3_rules.json")
x7, x15 = J("23_laion_i1_population/X7_rules.json")["X7-R1"], J("29_posthoc_controls/X15_rules.json")["rules"]
E = {}
for b, n in (("imagenet_c", "IN-C"), ("laion_c", "LAION-C")):
    a = x1[f"X1-R1|{b}"]; E[f"X1-R1 {n}"] = (a["p"], a["pass_ci"] and a["pass_spearman"])
    a = x3[f"X3-R1|{b}"]; E[f"X3-R1 {n}"] = (a["p_rule"], a["pass"])
    a = x15[f"{b}|all"]; E[f"X15-R1 {n}"] = (a["p"], a["pass_ci"])
E["X7-R1"] = (x7["p"], x7["pass_conditions"])
assert len(E) == 7
h = X.holm({k: v[0] for k, v in E.items()})
out = {k: {"p": E[k][0], "conditions_met": bool(E[k][1]), "p_holm": h[k][0], "holm_reject": bool(h[k][1]), "pass": bool(h[k][1] and E[k][1])}
       for k in sorted(E, key=lambda k: E[k][0])}
(D / "20_part20/HOLM.json").write_text(json.dumps(out, indent=1))
L = ["# Holm atas 7 uji konfirmatori PART 20 (α 0,05)", "", "| uji | p | p Holm | syarat lain terpenuhi | status |", "|---|---|---|---|---|"]
L += [f"| {k} | {v['p']:.4f} | {v['p_holm']:.4f} | {'ya' if v['conditions_met'] else 'tidak'} | {'LOLOS' if v['pass'] else '**GAGAL**'} |" for k, v in out.items()]
(D / "20_part20/HOLM.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
