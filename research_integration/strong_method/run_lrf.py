"""SM harness LRF = run_sm8 + the A2 factorial arms (PILOT_PACE_ABL.md A2, amendment A2-1; port_5080/PART4_5080_PROMPT.md).

Factor O in {reset, persistent} x refine lr scale s in {1, 2, 4, 6.5, 8, 10} (amendment A2-2); bootstrap (no adapted prompt yet) always native lr.
  RSxx  reset: model._build_prompt_optimizer = fresh torch.optim.AdamW([prompts], lr = lr (bootstrap) | lr * s (refine)),
        the constructor of DOCO._build_prompt_optimizer with only the lr changed; no state carried.
  PSxx  persistent: the PO_LR branch of run_sm8.install with PO_LR_SCALE replaced by s (run_sm8.PersistentAdamW,
        same build/harvest, po_state.pt across domains).
  RS10 (== A0) and PS65 (== PO_LR) are check aliases: RS10 is held to the A0 gates of run_sm8 (bitwise P1 parity on every
  batch, boundary parity); PS65 must reproduce the stored PO_LR run (checked by port_5080/lrf_chain.sh).
Every other arm is delegated to run_sm8 unchanged. run_sm8.py is not modified: install/run are recompiled in this
module's namespace from the run_sm8 source with the exact-once substitutions below, so port_5080/run_sm_linux.install
(which sets RUNS/P1/STREAM on the selected harness module) configures this module the same way.
Per-batch logs and outputs (pred, negent, used, logits, labels) are those of run_sm8. E3 logging (PART5 C5), output only:
<run>/e3_steps.csv, one row per optimizer step (bootstrap 50 + 1 per refine batch): batch, step index in the batch, AdamW
state step, state reset (fresh state at this step), lr, loss, grad norm, cos(grad_t, grad_t-1), delta-prompt norm,
exp_avg / exp_avg_sq norms, NaN/Inf flag, accepted/rejected of the batch (filled from the routing mask). Read-only torch
optimizer step pre/post hooks and a pass-through forward_and_adapt wrapper; values are cloned, never written back, so the
trajectory is unchanged (Gate 1 RS10 == P1 cache and Gate 2 PS65 == PO_LR are run with the logging on).
  VRDD_HARNESS=run_lrf python -B -m research_integration.port_5080.run_sm_linux --stream places365 --run RS25 --domain-index 0
"""
import ast
from pathlib import Path

from research_integration.strong_method import run_sm8 as _S8
from research_integration.strong_method.run_sm8 import *  # noqa: F401,F403  (G, rt, sha, R, RA, np, torch, json, ...)

for _k, _v in vars(_S8).items():  # private and module-level names too (HERE, P1ROOT, _os, ...)
    if not _k.startswith("__"):
        globals().setdefault(_k, _v)

# grid of amendment A2-2 (= PACE_FINAL_SPEC E3 / PART5 C5): s in {1, 2, 4, 6.5, 8, 10}; RS25/RS130/PS25/PS130 dropped (never run)
SCALES = {"10": 1.0, "20": 2.0, "40": 4.0, "65": 6.5, "80": 8.0, "100": 10.0}
LRF = {**{f"RS{k}": ("reset", v) for k, v in SCALES.items()}, **{f"PS{k}": ("persistent", v) for k, v in SCALES.items()}}
A0LIKE = ("A0", "A0X", "RS10")  # arms held to the A0 parity gates of run_sm8
ARMS = _S8.ARMS + tuple(LRF)
PersistentAdamW = _S8.PersistentAdamW
GateFailure = _S8.GateFailure

_LRF_INSTALL = '''
    if arm in LRF:
        _o, _s = LRF[arm]
        log["lrf"] = {"optimizer": _o, "refine_lr_scale": _s}
        if _o == "reset":
            model._build_prompt_optimizer = lambda: torch.optim.AdamW(
                [model.model.prompts], lr=model.lr if model.adapted_prompt_stats is None else model.lr * _s)
        else:
            model._build_prompt_optimizer = lambda: po.build(
                model.model.prompts, model.lr if model.adapted_prompt_stats is None else model.lr * _s)
'''
SUBS = {
    "install": [('    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n', 1,
                 '    log = {"calls": 0, "loss_stat_l12": None, "loss_stat_ml": None}\n' + _LRF_INSTALL)],
    "run": [('("A0", "A0X")', 3, "A0LIKE"),
            ('alog = install(model, "A0" if arm == "A0X" else arm, po, src_ml)\n', 1,
             'alog = install(model, "A0" if arm == "A0X" else arm, po, src_ml)\n        _E3 = E3Log(model, alog, out)\n'),
            ('alog["calls"] = 0\n', 1, 'alog["calls"] = 0\n            alog["batch"] = b\n'),
            ('acc["used"].append(used)', 1, '_E3.routing(b, int(used.sum()), int(used.size)); acc["used"].append(used)'),
            ('(out / "COMPLETE.json").write_text(', 1, '_E3.flush()\n        (out / "COMPLETE.json").write_text('),
            ('if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20"):', 1,
             'if upd in ("PO", "PO_ML", "PO_LR", "PO_LR_DP10", "PO_LR_DP20") or LRF.get(upd, ("",))[0] == "persistent":'),
            ('state["own_sha"] = {f: sha(HERE / f) for f in ("run_sm8.py",', 1,
             'state["own_sha"] = {f: sha(HERE / f) for f in ("run_lrf.py", "run_sm8.py",')],
}


class E3Log:
    """Read-only per-optimizer-step diagnostics (E3). Never modifies parameters, gradients or optimizer state."""
    FIELDS = ["batch", "step_in_batch", "adam_step", "state_reset", "lr", "loss", "grad_norm", "cos_grad_prev",
              "dprompt_norm", "exp_avg_norm", "exp_avg_sq_norm", "nonfinite", "accepted", "rejected"]

    def __init__(self, model, alog, out):
        self.alog, self.out, self.rows, self.prev_g, self.pre_p, self.k = alog, out, [], None, None, {}
        mod = sys.modules[type(model).__module__]
        fa = mod.forward_and_adapt

        def fa_logged(*a, **kw):
            r = fa(*a, **kw)
            if self.rows:
                self.rows[-1]["loss"] = float(r[1].detach())
            return r
        mod.forward_and_adapt = fa_logged
        build = model._build_prompt_optimizer

        def build_logged():
            opt = build()
            opt.register_step_pre_hook(self._pre)
            opt.register_step_post_hook(self._post)
            return opt
        model._build_prompt_optimizer = build_logged

    def _pre(self, opt, args, kwargs):
        with torch.no_grad():
            (p,) = opt.param_groups[0]["params"]
            g = p.grad.detach().double().flatten().clone()
            b = self.alog.get("batch", -1)
            self.k[b] = self.k.get(b, -1) + 1
            cos = float(torch.nn.functional.cosine_similarity(g, self.prev_g, dim=0)) if self.prev_g is not None else ""
            self.prev_g, self.pre_p = g, p.detach().double().clone()
            self.rows.append({"batch": b, "step_in_batch": self.k[b], "state_reset": not bool(opt.state.get(p)),
                              "lr": float(opt.param_groups[0]["lr"]), "loss": "", "grad_norm": float(g.norm()), "cos_grad_prev": cos,
                              "nonfinite": not bool(torch.isfinite(g).all())})

    def _post(self, opt, args, kwargs):
        with torch.no_grad():
            (p,) = opt.param_groups[0]["params"]
            st = opt.state[p]
            d = p.detach().double() - self.pre_p
            r = self.rows[-1]
            r.update({"adam_step": float(st["step"]), "dprompt_norm": float(d.norm()),
                      "exp_avg_norm": float(st["exp_avg"].detach().double().norm()),
                      "exp_avg_sq_norm": float(st["exp_avg_sq"].detach().double().norm())})
            r["nonfinite"] = r["nonfinite"] or not bool(torch.isfinite(d).all())

    def routing(self, b, accepted, n):
        for r in self.rows:
            if r["batch"] == b:
                r["accepted"], r["rejected"] = accepted, n - accepted

    def flush(self):
        with (self.out / "e3_steps.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, restval="", lineterminator="\n"); w.writeheader(); w.writerows(self.rows)


def _recompile():
    path = Path(_S8.__file__)
    text = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(text)
    for name, subs in SUBS.items():
        src = next(ast.get_source_segment(text, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        for old, n, new in subs:
            if src.count(old) != n:
                raise RuntimeError(f"run_lrf: {old!r} found {src.count(old)}x in run_sm8.{name}, expected {n}")
            src = src.replace(old, new)
        exec(compile(src, f"{path}:run_lrf.{name}", "exec"), globals())


_recompile()
