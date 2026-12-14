"""SM harness E8 = run_sm8 + the budget-limited TRIADE arms of PACE_FINAL_SPEC J / frozen_config.yaml E8 B1.

B1 (matched backward / optimizer budget, label "budget-limited"): TRIADE runs two trajectories (C8); here each refines on
half of the batches so that the two together make one backward per batch, as PACE (PO_LR, one refine per batch):
  PO_LR_B1E       PO_LR (persistent AdamW, lr x 6.5) that refines on even batch indices only (class trajectory)
  PO_LR_B1O_ALL   PO_LR_ALL (admits every sample) that refines on odd batch indices only (score trajectory)
On a skipped batch the native DOCO forward runs without its adaptation branch: routing (FIFO + KMeans) as native, routed-ID
samples inferred with the saved prompt (DOCO._infer_id_without_adaptation), routed-OOD as native; no optimizer step, no
saved-prompt update. The bootstrap (no adapted prompt yet) always runs. Everything else is run_sm8 unchanged (recompiled in
this namespace with exact-once substitutions; run_sm8.py is not modified); the refine-count gate expects 0 calls on skips.
  VRDD_HARNESS=run_e8 python -B -m research_integration.port_5080.run_sm_linux --stream places365 --run PO_LR_B1E --domain-index 0
"""
import ast
from pathlib import Path

from research_integration.strong_method import run_sm8 as _S8
from research_integration.strong_method.run_sm8 import *  # noqa: F401,F403

for _k, _v in vars(_S8).items():
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)

B1 = {"PO_LR_B1E": 0, "PO_LR_B1O": 1}  # refine when batch index % 2 == value
UPDATES = _S8.UPDATES + tuple(B1)
ARMS = _S8.ARMS + ("PO_LR_B1E", "PO_LR_B1O_ALL")
GateFailure = _S8.GateFailure
PersistentAdamW = _S8.PersistentAdamW

_B1_INSTALL = '''
    if arm in B1:
        model._build_prompt_optimizer = lambda: po.build(model.model.prompts,
                                                         model.lr if model.adapted_prompt_stats is None else model.lr * PO_LR_SCALE)
        _par = B1[arm]
        _fwd = model.forward

        def _b1_forward(x, admission_fn=None):
            skip = model.adapted_prompt_stats is not None and log.get("batch", 0) % 2 != _par
            log["expected_calls"] = 0 if skip else 1
            if not skip:
                return _fwd(x, admission_fn)
            split = model._split_batch(x, admission_fn=admission_fn)
            out_id = model._infer_id_without_adaptation(split["x_id"])
            out_ood = model._infer_ood(split["x_ood"])
            zero = torch.tensor(0.0).cuda()
            return (model._merge_outputs(out_id, out_ood, split["id_mask"]), zero, zero, zero, split["id_mask"])
        model.forward = _b1_forward
        log["b1_refine_parity"] = _par
'''
SUBS = {
    "install": [('    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n', 1,
                 '    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n' + _B1_INSTALL)],
    "run": [('alog["calls"] = 0\n', 1, 'alog["calls"] = 0\n            alog["batch"] = b\n'),
            ('if not (index == 0 and b == 0) and adapted and alog["calls"] != 1:', 1,
             'if not (index == 0 and b == 0) and adapted and alog["calls"] != alog.get("expected_calls", 1):'),
            ('if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20"):', 1,
             'if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20") or upd in B1:'),
            ('state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm8.py",', 1,
             'state["own_sha"] = {f: sha(HERE / f) for f in ("run_e8.py", "run_sm8.py",')],
}


def _recompile():
    path = Path(_S8.__file__)
    text = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    for name, subs in SUBS.items():
        src = next(ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        for old, n, new in subs:
            if src.count(old) != n:
                raise RuntimeError(f"run_e8: {old!r} found {src.count(old)}x in run_sm8.{name}, expected {n}")
            src = src.replace(old, new)
        exec(compile(src, f"{path}:run_e8.{name}", "exec"), globals())


_recompile()
