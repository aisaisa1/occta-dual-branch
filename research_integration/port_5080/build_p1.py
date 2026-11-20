"""Build the 5080 P1 cache (DOCO+P1, seed 1) by replaying the 3060 sample lists through the archived runtime.

Same code path that produced the 3060 cache (`e0028_compat` archived runtime `run_stream`). Only two things differ, both
in memory:
1. `octta_data.load_eval_with_ood` returns a *replay* loader that yields the recorded 3060 samples in the recorded order
   (canonical 3060 path strings as sample IDs; files opened through `linux_paths.to_linux`).
2. The preflight report is synthesised from the recorded sample lists (the static Windows preflight is not run).
   Each domain's sample-ID hash is checked against the 3060 `metrics.json` before anything runs.

Usage (repo root, env vars as in linux_paths.py):
  python -B -m research_integration.port_5080.build_p1 --stream places365 --output-root /path/P1CACHE [--resume]
  python -B -m research_integration.port_5080.build_p1 --stream places365 --output-root /path/SMOKE --smoke-domains 1
Writes <output-root>/P1/<stream>/... (same layout as the 3060 cache) and <output-root>/P1_5080_MANIFEST_<stream>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_integration import e0028_compat  # noqa: E402
from research_integration.port_5080 import linux_paths as LP  # noqa: E402

rt = e0028_compat.install_runtime()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import octta_data  # noqa: E402  (runtime put imagenet/ on sys.path)
from torch.utils.data import DataLoader  # noqa: E402

CHECKPOINT = REPO / ("reproduction_setup/.runtime/hf-cache/hub/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/"
                     "snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors")
CHECKPOINT_SHA256 = "32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b"
REF = REPO / "research_integration/strong_method/reference_3060/P1"


class ReplayDataset(octta_data.OODImageFolder):
    """Recorded samples in recorded order. Subclass of OODImageFolder so path_util returns the canonical string."""

    def __init__(self, samples, labels, transform):  # noqa: D401  (no directory scan)
        torch.utils.data.Dataset.__init__(self)
        self.root = LP.CANONICAL_PREFIX
        self.samples = [str(s) for s in samples]
        self.labels = [int(v) for v in labels]
        self.transform = transform
        self.loader = octta_data.default_loader

    def __getitem__(self, index):
        sample = self.loader(LP.to_linux(self.samples[index]))
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, self.labels[index]


def load_lists(stream):
    z = np.load(LP.HERE / "p1_samples" / f"{stream}.npz", allow_pickle=False)
    out = {}
    for i, c in enumerate(rt.CORRUPTIONS):
        k = f"{i:02d}_{c}"
        out[c] = {"key": k, "paths": z[f"{k}__paths"].tolist(), "labels": z[f"{k}__labels"],
                  "batch_idx": z[f"{k}__batch_idx"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True, choices=["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"])
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-domains", type=int, help="run only the first N domains (separate output root!)")
    a = ap.parse_args(argv)

    if LP.sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint hash mismatch")
    lists = load_lists(a.stream)
    manifest_rows = []
    for c, v in lists.items():
        ref = json.loads((REF / a.stream / "domains" / v["key"] / "metrics.json").read_text(encoding="utf-8"))
        h = rt.paths_hash(v["paths"])
        if h != ref["sample_id_sha256"] or len(v["paths"]) != 9984:
            raise SystemExit(f"{a.stream}/{v['key']}: recorded list does not hash to the 3060 sample_id_sha256")
        if not np.array_equal(v["batch_idx"], np.repeat(np.arange(156), 64)):
            raise SystemExit(f"{v['key']}: unexpected batch layout")
        manifest_rows.append({"corruption": c, "sample_id_sha256": h})
    missing = [p for v in lists.values() for p in v["paths"][:64] if not LP.to_linux(p).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} first-batch files missing, e.g. {missing[0]}")

    def replay_load_eval_with_ood(cfg, severity, corruption_type):
        v = lists[corruption_type]
        ds = ReplayDataset(v["paths"], v["labels"], octta_data._build_eval_transform(cfg))
        # Amendment A4: own generator seeded like octta_data._build_loader, so the iterator base seed is drawn from it
        # and not from the global CPU RNG (which the native loader never touches).
        g = torch.Generator()
        g.manual_seed(int(cfg.RNG_SEED))
        return DataLoader(ds, batch_size=int(cfg.TEST.BATCH_SIZE), shuffle=False, num_workers=4, drop_last=True,
                          worker_init_fn=octta_data.seed_worker, generator=g)

    octta_data.load_eval_with_ood = replay_load_eval_with_ood
    source_stats = LP.install_source_stats()  # PROTOCOL_PARITY_5080 amendment A1
    if a.smoke_domains:
        rt.CORRUPTIONS = tuple(rt.CORRUPTIONS[: a.smoke_domains])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    report = {"status": "SYNTHESISED_FROM_3060_SAMPLE_LISTS", "checkpoint": {"sha256": CHECKPOINT_SHA256},
              "sample_manifest": {a.stream: manifest_rows}, "a0_reuse": {}, "protocol_identity_sha256": None}
    out = Path(a.output_root)
    t0 = time.perf_counter()
    res = rt.run_stream(out, LP.DATA_ROOT, "P1", a.stream, a.resume, report)
    root = out / "P1" / a.stream
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json",))
    LP.write_json(out / f"P1_5080_MANIFEST_{a.stream}.json", {
        "stream": a.stream, "result": res, "runtime_s": time.perf_counter() - t0, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0), "data_root": str(LP.DATA_ROOT),
        "smoke_domains": a.smoke_domains, "amendment_A1_source_stats": source_stats,
        "sha256": {str(p.relative_to(out / "P1")).replace("\\", "/"): LP.sha256(p) for p in files}})
    print(json.dumps({"stream": a.stream, "result": res.get("status")}))


if __name__ == "__main__":
    main()
