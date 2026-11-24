"""3060 side (CPU, read-only on the 3060 caches): export what the 5080 needs to replay LAION-C (Table 2) exactly.

For each of the 6 OOD streams (ImageNet-L x OOD-L, intensity 3, 6 corruptions; PROTOCOL_LAION.md):
  p1_samples/laion_<stream>.npz           per domain NN_<corruption>__{paths,labels,batch_idx,preds,native_routing_mask,
                                          score_energy,score_ent} of the 3060 LAION DOCO+P1 cache (logits omitted)
  p1_samples/laion_<stream>_INITIAL_STATE.json
  laion_ref/P1/<stream>/domains/<NN_c>/metrics.json   3060 P1 metrics (sample_id_sha256 = replay gate of build_p1_laion)
  laion_ref/dino_<stream>_00_first256.npz first 256 DINOv2-L lc logits of domain 0 from the 3060 (cross-machine DINO gate)
  laion_ref/SOURCE_SHA256.json            sha256 of every source file (provenance)
Paths stay the canonical 3060 strings (E:\\DOCO\\...); the 5080 maps that prefix to VRDD_DATA_ROOT (laion_linux.py).
  python -B -m research_integration.port_5080.laion_export
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path("E:/DOCO_PREPROCESSING/LAION_P1/P1")
DINO3060 = Path("E:/DOCO_DB_3060/dinov2_l14_lc/laion_c")
ST = ["places365", "textures", "inaturalist", "sun", "ssb_hard", "ninco"]
CORR = ["mosaic", "vertical_lines", "glitched", "luminance", "geometric_shapes", "sticker"]
KEEP = ["paths", "labels", "batch_idx", "preds", "native_routing_mask", "score_energy", "score_ent"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    prov = {}
    for st in ST:
        out = {}
        for i, c in enumerate(CORR):
            k = f"{i:02d}_{c}"
            d = SRC / st / "domains" / k
            with np.load(d / "samples.npz", allow_pickle=False) as z:
                for f in KEEP:
                    out[f"{k}__{f}"] = z[f]
            prov[f"{st}/{k}/samples.npz"] = sha(d / "samples.npz")
            r = HERE / "laion_ref" / "P1" / st / "domains" / k
            r.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(d / "metrics.json", r / "metrics.json")
        assert all(len(out[f"{f'{i:02d}_{c}'}__paths"]) == 9984 for i, c in enumerate(CORR))
        np.savez_compressed(HERE / "p1_samples" / f"laion_{st}.npz", **out)
        shutil.copyfile(SRC / st / "INITIAL_STATE.json", HERE / "p1_samples" / f"laion_{st}_INITIAL_STATE.json")
        fd = DINO3060 / st / "00_mosaic.npz"
        if fd.is_file():
            with np.load(fd) as z:
                np.savez_compressed(HERE / "laion_ref" / f"dino_{st}_00_first256.npz", logits=z["logits"][:256], labels=z["labels"][:256])
            prov[f"dino/{st}/00_mosaic.npz"] = sha(fd)
        print(st, "exported", flush=True)
    (HERE / "laion_ref" / "SOURCE_SHA256.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
