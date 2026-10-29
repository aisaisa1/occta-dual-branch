"""Read-only native-environment index/path reference; NEVER decodes images.

Executed by preflight in a separate interpreter, with cwd=imagenet for the
original CustomImageFolder's relative index files. No model/benchmark calls.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "imagenet"))
    import torch
    from torch.utils.data import DataLoader
    from octta_data import OODImageFolder, _subset_ood_dataset
    from robustbench.data import CustomImageFolder

    torch.set_num_threads(1)
    ids = CustomImageFolder(str(args.data_root / "ImageNet-C/gaussian_noise/5"))
    ood = OODImageFolder(args.data_root / "PLACES365-C/gaussian_noise/5/val_256")
    subset = _subset_ood_dataset(ood, SimpleNamespace(RNG_SEED=1, CORRUPTION=SimpleNamespace(NUM_OOD_SAMPLES=5000)))
    loader = DataLoader(range(10000), batch_size=64, shuffle=True, num_workers=0,
                        drop_last=True, generator=torch.Generator().manual_seed(1))
    prefix = list(itertools.chain.from_iterable(b.tolist() for b in itertools.islice(loader, 3)))
    rows = []
    for index in prefix:
        if index < 5000:
            path, label = ids.samples[index]
        else:
            path, label = ood.samples[int(subset.indices[index - 5000])], -1
        rows.append({"combined_index": index, "path": str(Path(path).resolve()), "label": label})
    print("D0_NATIVE_METADATA=" + json.dumps({"torch": torch.__version__, "rows": rows,
        "native_dataset_code": True, "image_decode": False, "gpu_used": False,
        "index_only_workers": 0, "native_image_workers": 4}))


if __name__ == "__main__":
    main()
