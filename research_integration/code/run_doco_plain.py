"""Gate C: plain (unmodified-path) runner used for equivalence checking.

Executes the original DOCO evaluation path:
  - load_cfg_from_args (identical seeding / determinism flags)
  - robustbench load_model + build_adaptation_model (incl. obtain_src_stat)
  - octta_data.load_eval_with_ood (original loader)
  - octta_metrics.get_metrics (original metrics), with a passive recording
    wrapper on the model's forward that stores the very same outputs
    get_metrics consumes (no numerical interference).

Outputs: logits npz, metrics json, state fingerprint json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

REPO = Path(r"C:\Users\s2\cl try\DOCO\imagenet")
sys.path.insert(0, str(REPO))

from conf import cfg, load_cfg_from_args  # noqa: E402
from octta_data import load_eval_with_ood  # noqa: E402
from octta_metrics import get_metrics  # noqa: E402
from octta_methods import build_adaptation_model  # noqa: E402
from robustbench.model_zoo.enums import ThreatModel  # noqa: E402
from robustbench.utils import load_model  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from run_doco_instrumented import state_fingerprint  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--logits_out", default=None)
    parser.add_argument("--metrics_out", default=None)
    parser.add_argument("--state_out", default=None)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    sys.argv = [
        "run_doco_plain",
        "--cfg", args.cfg,
        "--data_dir", args.data_dir,
    ] + (args.opts or [])
    cli_args = load_cfg_from_args("plain doco cell (equivalence reference)")

    t0 = time.time()
    base_model = load_model(
        cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions
    ).cuda()
    model = build_adaptation_model(cfg, cli_args, base_model)
    build_t = time.time() - t0
    print(f"[plain] model built in {build_t:.1f}s", flush=True)

    recorded = {"logits": [], "preds": [], "labels": [], "id_mask": []}
    orig_forward = model.forward

    def recording_forward(x):
        out = orig_forward(x)
        if isinstance(out, tuple):
            logits, id_mask = out[0], out[4]
            recorded["id_mask"].append(
                id_mask.detach().cpu().numpy().astype(np.int8)
            )
        else:
            logits = out
        recorded["logits"].append(logits.detach().float().cpu().numpy())
        recorded["preds"].append(logits.argmax(1).detach().cpu().numpy())
        return out

    model.forward = recording_forward

    severity = cfg.CORRUPTION.SEVERITY[0]
    corruption = cfg.CORRUPTION.TYPE[0]
    test_loader = load_eval_with_ood(cfg, severity, corruption)
    device = torch.device("cuda")

    t0 = time.time()
    metrics = get_metrics(model, test_loader, device=device, desc_text="equivalence", cfg=cfg)
    run_t = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**2
    print(f"[plain] get_metrics done in {run_t:.1f}s, peak {peak:.0f} MiB", flush=True)

    state = state_fingerprint(model)

    if args.logits_out:
        np.savez_compressed(
            args.logits_out,
            logits=np.concatenate(recorded["logits"]),
            preds=np.concatenate(recorded["preds"]),
        )
    if args.metrics_out:
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.state_out:
        Path(args.state_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.state_out).write_text(
            json.dumps({
                "state": state,
                "build_s": build_t,
                "run_s": run_t,
                "peak_mib": peak,
                "metrics": metrics,
                "corruption": corruption,
                "severity": int(severity),
                "num_ex": int(cfg.CORRUPTION.NUM_EX),
                "num_ood": int(cfg.CORRUPTION.NUM_OOD_SAMPLES),
                "seed": int(cfg.RNG_SEED),
            }, indent=2),
            encoding="utf-8",
        )
    print("[plain] done", flush=True)


if __name__ == "__main__":
    main()
