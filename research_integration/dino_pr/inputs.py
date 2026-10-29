"""Explicit local image manifests; no dataset discovery, sampling or writes."""
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .artifacts import read_json
from .preprocessing import build_preprocess


class ManifestImages(Dataset):
    def __init__(self, path, source=False):
        path = Path(path).resolve()
        spec = read_json(path)
        self.samples = spec["samples"]
        if not self.samples:
            raise ValueError("Empty image manifest")
        seen = set()
        paths = set()
        self.transform = build_preprocess()
        for row in self.samples:
            identity, label = row["sample_id"], row["label"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError("Sample IDs must be nonempty and unique")
            if type(label) is not int or not (0 if source else -1) <= label < 1000:
                raise ValueError("Expected source labels 0..999, smoke OOD=-1")
            local = (path.parent / row["path"]).resolve()
            if not local.is_file() or local in paths:
                raise ValueError(f"Missing or duplicate input image: {local}")
            row["path"] = str(local)
            seen.add(identity)
            paths.add(local)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample["path"]) as image:
            tensor = self.transform(image)
        # Labels are for evaluator provenance only, not exposed to DOCO/source fitting.
        return tensor, sample["sample_id"]


def check_smoke_size(dataset):
    if len(dataset) != 3 * 64:
        raise ValueError("D0 smoke requires exactly 192 images: 3 ordered batches of 64")


def check_source_disjoint(source, smoke):
    if {s["path"] for s in source.samples} & {s["path"] for s in smoke.samples}:
        raise ValueError("Source candidates and smoke images must be disjoint")
    if {s["sample_id"] for s in source.samples} & {s["sample_id"] for s in smoke.samples}:
        raise ValueError("Source candidates and smoke base-image identities must be disjoint")
