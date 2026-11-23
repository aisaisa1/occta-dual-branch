"""PROTOCOL_ST1 Stage 0 checks that are not a stream run (5080, GPU):
G0a parity: raw path (SharedTrunk + DinoFacade) vs the official hub lc model on the first 64 images of Places365 domain 0,
    max |dlogit| <= 1e-3 and identical argmax, for k in 12/18/21.
G0b-mem: one batch of 64, prompted forward + backward of DOCO's loss through one branch, peak reserved VRAM for k 12/18/21.
G0c sample layout: every stream list has 9984 rows, labels -1 on exactly 4992, file sha recorded.
Writes $ST_ROOT/STAGE0_CHECKS.json.   python -B -m research_integration.shared_trunk.st_stage0
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "imagenet")):
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from research_integration.shared_trunk import prompt_dino as PD  # noqa: E402
from research_integration.shared_trunk import run_st as RS  # noqa: E402


def main():
    root = Path(os.environ.get("ST_ROOT") or (Path(os.environ["VRDD_WORK_ROOT"]) / "DOCO_ST"))
    root.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    import method.doco as doco
    lc = PD.load_dinov2_lc_local().cuda().eval()
    x, lab, _ = next(RS.stream_loader("places365", 0))
    x = x.cuda()
    out = {"G0a": {}, "G0b_mem_gib": {}, "G0c": {}}
    with torch.no_grad():
        ref = lc(x)
    ok_a = True
    for k in (12, 18, 21):
        tr = PD.SharedTrunk(lc, k); fac = PD.DinoFacade(lc).cuda()
        with torch.no_grad():
            lg = fac.forward_head(tr.get(x)[2])
        err = float((lg - ref).abs().max()); same = bool((lg.argmax(1) == ref.argmax(1)).all())
        out["G0a"][k] = {"max_err": err, "argmax_equal": same}
        ok_a &= err <= 1e-3 and same
    out["G0a"]["pass"] = ok_a
    src = (torch.ones(1024, device="cuda"), torch.zeros(1024, device="cuda"))
    for k in (12, 18, 21):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        tr = PD.SharedTrunk(lc, k); pd = PD.PromptDINO(tr, 8).cuda(); pd.prompts.requires_grad_(True)
        opt = torch.optim.AdamW([pd.prompts], lr=0.1)
        try:
            with torch.no_grad():
                raw = pd.forward_raw_features(x)[:, 0]
            doco.forward_and_adapt(x, pd, opt, src, raw, 0.5)
            torch.cuda.synchronize()
            out["G0b_mem_gib"][k] = torch.cuda.max_memory_reserved() / 2**30
        except torch.cuda.OutOfMemoryError:
            out["G0b_mem_gib"][k] = "OOM"
        del tr, pd, opt
    for st in ("places365", "ssb_hard", "textures", "inaturalist", "sun", "ninco"):
        f = RS.LISTS / f"{st}.npz"
        z = np.load(f)
        bad = [c for i, c in enumerate(RS.CORR) if len(z[f"{i:02d}_{c}__paths"]) != 9984
               or int((z[f"{i:02d}_{c}__labels"] < 0).sum()) != 4992]
        out["G0c"][st] = {"sha256": RS.sha_file(f), "bad_domains": bad}
    out["G0c"]["pass"] = all(not v["bad_domains"] for k, v in out["G0c"].items() if k != "pass")
    out["k12_admitted"] = isinstance(out["G0b_mem_gib"][12], float) and out["G0b_mem_gib"][12] <= 15.0
    (root / "STAGE0_CHECKS.json").write_text(json.dumps(out, indent=1))
    print("STAGE0", json.dumps(out))
    if not (ok_a and out["G0c"]["pass"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
