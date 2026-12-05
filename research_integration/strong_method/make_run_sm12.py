"""Generate run_sm12.py from run_sm11.py by asserted replacements (PROTOCOL_SM12_MLLATE.md). run_sm11.py is not touched.
  python -B -m research_integration.strong_method.make_run_sm12
Every replacement must match exactly once (count asserted), so a drift of run_sm11.py stops the generation.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, DST = HERE / "run_sm11.py", HERE / "run_sm12.py"

REPL = [
    # docstring header
    ('"""SM harness v11 = run_sm8 + arms PO_LR_LN3',
     '"""SM harness v12 = run_sm11 + arms PO_LR_MLL3 / PO_LR_MLL2 (PROTOCOL_SM12_MLLATE.md, frozen 2026-12-05): PO_LR with the\n'
     'ML loss path restricted to the CLS moments of layers {10, 11, 12} / {11, 12} (layer 12 = native target). Generated\n'
     'by make_run_sm12.py; the ML / PO_ML arms are unchanged (layer set = all 12).\n'
     'SM harness v11 = run_sm8 + arms PO_LR_LN3'),
    # arms + layer sets
    ('"PO_LR_LN3", "PO_LR_LN4")\nLN_LR',
     '"PO_LR_LN3", "PO_LR_LN4", "PO_LR_MLL3", "PO_LR_MLL2")\n'
     'MLL = {"PO_LR_MLL3": (10, 11, 12), "PO_LR_MLL2": (11, 12)}  # PROTOCOL_SM12 (1-indexed CLS layers; 12 = native)\n'
     'assert all(12 in v for v in MLL.values())\n'
     'LN_LR'),
    # PO_LR learning-rate scaling for the MLL arms
    ('    if arm in ("PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4"):\n',
     '    if arm in ("PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4") or arm in MLL:\n'),
    # ML loss path with a layer set
    ('    if arm in ("ML", "PO_ML"):\n        mu_s = src_ml["mean"].cuda()',
     '    if arm in ("ML", "PO_ML") or arm in MLL:\n'
     '        layers = MLL.get(arm, tuple(range(1, 13)))  # PROTOCOL_SM12; ML / PO_ML: all 12 layers as before\n'
     '        log["layers"] = layers\n'
     '        mu_s = src_ml["mean"].cuda()'),
    ('            for li, c in enumerate(cls):\n                sd, mu = torch.std_mean(c, dim=0)\n',
     '            for li, c in enumerate(cls):\n'
     '                if li + 1 not in layers:\n'
     '                    continue\n'
     '                sd, mu = torch.std_mean(c, dim=0)\n'),
    ('            log["loss_stat_ml"] = float(loss_stat)\n',
     '            log["loss_stat_ml"] = float(loss_stat)\n'
     '            log["loss_terms"] = ";".join(f"{float(t):.6g}" for t in terms)\n'),
    # persistent optimizer state across batches / domains
    ('        if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4"):\n',
     '        if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20", "PO_LR_LN3", "PO_LR_LN4") or upd in MLL:\n'),
    # per-layer source statistics
    ('        if upd in ("ML", "PO_ML", "SS", "SS10"):\n',
     '        if upd in ("ML", "PO_ML", "SS", "SS10") or upd in MLL:\n'),
    # provenance
    ('state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm11.py", "PROTOCOL_SM11.md",',
     'state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm12.py", "PROTOCOL_SM12_MLLATE.md", "make_run_sm12.py", '
     '"run_sm11.py", "PROTOCOL_SM11.md",'),
    # per-batch per-layer loss terms
    ('"loss_stat_ml": alog["loss_stat_ml"],',
     '"loss_stat_ml": alog["loss_stat_ml"], "loss_terms": alog.get("loss_terms", ""),'),
]


def main():
    s = SRC.read_text(encoding="utf-8")
    for old, new in REPL:
        n = s.count(old)
        assert n == 1, (n, old[:80])
        s = s.replace(old, new)
    DST.write_text(s, encoding="utf-8", newline="\n")
    print(f"wrote {DST.name} ({len(REPL)} replacements)")


if __name__ == "__main__":
    main()
