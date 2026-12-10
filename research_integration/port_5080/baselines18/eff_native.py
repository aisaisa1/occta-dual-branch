"""PART 18 (A18) efficiency of a native comparator: k2_plugin/run_native_logits.py imported UNCHANGED (its evaluate() is the
native octta_main.py loop plus the read-only logit dump, which has no off switch -> dump ON for every native row). This file
only adds timers and torch peak memory; NVML is sampled by the parent (baselines18/eff_launch.py).

Per domain: start = right before the first batch is requested from the loader (first __iter__ of the label tap, after a
cuda synchronize); end = after that domain's npz/json are written (taken, after a cuda synchronize, at the next domain's
reset_model_if_needed call or at log_final_summary for the last domain). Same span as the harness's runtime_s.
Run from imagenet/ with the octta_main.py arguments and K2P_OUT=<dir>:
  cd imagenet && K2P_OUT=<dir> python -B ../research_integration/port_5080/baselines18/eff_native.py --cfg cfgs/ood_tent.yaml ...
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

T_PROC = time.perf_counter()
sys.path.insert(0, os.getcwd())  # imagenet/
_spec = importlib.util.spec_from_file_location(
    "run_native_logits", Path(__file__).resolve().parents[1] / "k2_plugin" / "run_native_logits.py")
rnl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rnl)
import torch  # noqa: E402

DOM = []  # [{"start": t, "end": t}]


def _sync():
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def _close():
    if DOM and "end" not in DOM[-1]:
        _sync()
        DOM[-1]["end"] = time.perf_counter()


_iter = rnl.LabelTap.__iter__


def _tap_iter(self):
    _sync()
    DOM.append({"start": time.perf_counter()})
    yield from _iter(self)


rnl.LabelTap.__iter__ = _tap_iter
_reset = rnl.reset_model_if_needed


def _reset_timed(*a, **k):
    _close()
    return _reset(*a, **k)


rnl.reset_model_if_needed = _reset_timed
_final = rnl.log_final_summary


def _final_timed(*a, **k):
    _close()
    return _final(*a, **k)


rnl.log_final_summary = _final_timed

if __name__ == "__main__":
    rnl.evaluate(">>>>> OCTTA >>>>>> Corruption evaluation (ImageNet-C / LAION-C).")
    out = rnl.OUT
    doms = sorted(out.glob("[0-9][0-9]_*.json"))
    rec = []
    for i, (t, f) in enumerate(zip(DOM, doms)):
        r = json.loads(f.read_text())
        s = t["end"] - t["start"]
        rec.append({"domain": r["domain"], "n": r["n"], "s": s, "ms_img": 1000 * s / r["n"], "acc": r["metrics"].get("acc"),
                    "finite": r["finite"], "order_verified": r["order_verified"]})
    res = {"domains": rec, "n_timed": len(DOM), "proc_wall_s": time.perf_counter() - T_PROC,
           "torch_alloc_peak_mib": torch.cuda.max_memory_allocated() / 2**20,
           "torch_reserved_peak_mib": torch.cuda.max_memory_reserved() / 2**20,
           "device": torch.cuda.get_device_name(0), "logit_dump": "on (wrapper has no switch)"}
    (out / "eff18.json").write_text(json.dumps(res, indent=1))
    print("EFF18", json.dumps(res), flush=True)
