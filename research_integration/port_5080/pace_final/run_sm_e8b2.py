"""E8 B2 (TRIADE budget-limited, matched wall clock; frozen_config.yaml E8 B2) and its idle-GPU calibration arms.

Harness = strong_method/run_e8 (itself run_sm8 + exact-once substitutions, files unchanged). This wrapper recompiles run_sm8's
install / run in the run_e8 namespace with the same substitutions as run_e8 B1, the skip rule generalised to a periodic
schedule (period P, offset o: refine when batch % P == o; P 0 = never refine after the bootstrap):
  PO_LR_B2N, PO_LR_B2N_ALL   calibration: class / score trajectory that never refines after the bootstrap (idle GPU, timing)
  PO_LR_B2C                  class trajectory (PO_LR), refines on batches b % P == 0
  PO_LR_B2S_ALL              score trajectory (PO_LR_ALL), refines on batches b % P == P // 2
P is written in frozen_config.yaml (E8 B2_rate) from the calibration before any B2 run; it is read from E8B2_PERIOD below.
Skipped batch = the run_e8 B1 skip (native routing, saved-prompt inference for routed-ID, no optimizer step). B1 arms keep
their parity rule (period 2). The bootstrap (no adapted prompt yet) always runs.
  python -B -m research_integration.port_5080.pace_final.run_sm_e8b2 --stream places365 --run PO_LR_B2C --domain-index 0
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path

E8B2_PERIOD = None  # set from the calibration (frozen_config.yaml E8 B2_rate) before any B2 run

os.environ["VRDD_HARNESS"] = "run_e8"
ap = argparse.ArgumentParser()
ap.add_argument("--stream", required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--domain-index", type=int, required=True)
ap.add_argument("--batches", type=int)
ap.add_argument("--tag", default="main")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

from research_integration.port_5080 import run_sm_linux as L  # noqa: E402
from research_integration.strong_method import run_e8 as E  # noqa: E402
from research_integration.strong_method import run_sm8 as S8  # noqa: E402

if L.S is not E:
    raise SystemExit("run_sm_linux harness is not run_e8")
SCHED = {"PO_LR_B1E": (2, 0), "PO_LR_B1O": (2, 1), "PO_LR_B2N": (0, 0)}  # keys = update names (arm without _ALL)
if E8B2_PERIOD:
    SCHED.update({"PO_LR_B2C": (E8B2_PERIOD, 0), "PO_LR_B2S": (E8B2_PERIOD, E8B2_PERIOD // 2)})
E.SCHED = SCHED
E.UPDATES = E.UPDATES + tuple(k for k in SCHED if k not in E.UPDATES)
E.ARMS = E.UPDATES + tuple(u + "_ALL" for u in E.UPDATES)
if a.run not in E.ARMS:
    raise SystemExit(f"{a.run}: unknown arm or B2 period not set")

_INSTALL = '''
    if arm in SCHED:
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts,
                                                         model.lr if model.adapted_prompt_stats is None else model.lr * PO_LR_SCALE)
        _per, _off = SCHED[arm]
        _fwd = model.forward

        def _b2_forward(x, admission_fn=None):
            b = log.get("batch", 0)
            skip = model.adapted_prompt_stats is not None and (_per == 0 or b % _per != _off)
            log["expected_calls"] = 0 if skip else 1
            if not skip:
                return _fwd(x, admission_fn)
            split = model._split_batch(x, admission_fn=admission_fn)
            out_id = model._infer_id_without_adaptation(split["x_id"])
            out_ood = model._infer_ood(split["x_ood"])
            zero = torch.tensor(0.0).cuda()
            return (model._merge_outputs(out_id, out_ood, split["id_mask"]), zero, zero, zero, split["id_mask"])
        model.forward = _b2_forward
        log["refine_schedule"] = [_per, _off]
'''
SUBS = {
    "install": [('    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n', 1,
                 '    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n' + _INSTALL)],
    "run": [('alog["calls"] = 0\n', 1, 'alog["calls"] = 0\n            alog["batch"] = b\n'),
            ('if not (index == 0 and b == 0) and adapted and alog["calls"] != 1:', 1,
             'if not (index == 0 and b == 0) and adapted and alog["calls"] != alog.get("expected_calls", 1):'),
            ('if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20"):', 1,
             'if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20") or upd in SCHED:'),
            ('state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm8.py",', 1,
             'state["own_sha"] = {"run_sm_e8b2.py": E8B2_SHA, **{f: sha(HERE / f) for f in ("run_e8.py", "run_sm8.py",'),
            ('"PROTOCOL_SM8.md", "PROTOCOL_SM9.md")}', 1, '"PROTOCOL_SM8.md", "PROTOCOL_SM9.md")}}')],
}
E.E8B2_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
path = Path(S8.__file__)
text = path.read_text(encoding="utf-8-sig")
tree = ast.parse(text)
for name, subs in SUBS.items():
    src = next(ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    for old, n, new in subs:
        if src.count(old) != n:
            raise RuntimeError(f"run_sm_e8b2: {old!r} found {src.count(old)}x in run_sm8.{name}, expected {n}")
        src = src.replace(old, new)
    exec(compile(src, f"{path}:run_sm_e8b2.{name}", "exec"), vars(E))
L.install(a.stream)
print({"e8b2": a.run, "schedule": SCHED.get(a.run.replace("_ALL", ""), "native"), "sha": E.E8B2_SHA[:12]}, flush=True)
E.run(a.run, a.domain_index, a.batches, a.tag, a.seed)
