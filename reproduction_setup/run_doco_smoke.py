"""Small real-data DOCO smoke with observational K/S/U diagnostics."""
import argparse
import copy
import csv
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image
from safetensors.torch import load_file
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


REPO = Path(__file__).resolve().parents[1]
IMAGENET_DIR = REPO / "imagenet"
sys.path.insert(0, str(IMAGENET_DIR))
from conf import cfg as default_cfg  # noqa: E402
from method import doco  # noqa: E402
from octta_methods import setup_optimizer  # noqa: E402


SEED = 1
DEFAULT_SMOKE_SIZE = 200
CORRUPTION = "gaussian_noise"
SEVERITY = 5


def gaussian_noise(image, severity):
    scales = [0.08, 0.12, 0.18, 0.26, 0.38]
    array = np.asarray(image).astype(np.float32) / 255.0
    noisy = array + np.random.normal(size=array.shape, scale=scales[severity - 1])
    return Image.fromarray(np.uint8(np.clip(noisy, 0, 1) * 255))


def prepare_unknown_subset(root, size):
    source_dir = root / "PLACES365" / "val_256"
    output_dir = root / "PLACES365-C" / CORRUPTION / str(SEVERITY) / "val_256"
    output_dir.mkdir(parents=True, exist_ok=True)
    source_paths = sorted(p for p in source_dir.iterdir() if p.is_file())[:size]
    if len(source_paths) != size:
        raise RuntimeError("Places365 smoke source is incomplete")

    for index, source_path in enumerate(source_paths):
        output_path = output_dir / f"smoke_{index:04d}.JPEG"
        if output_path.exists():
            continue
        np.random.seed(SEED + index)
        with Image.open(source_path).convert("RGB") as image:
            corrupted = gaussian_noise(image.resize((224, 224)), SEVERITY)
            corrupted.save(output_path, format="JPEG", quality=95)
    return output_dir


class SmokeDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]).convert("RGB") as image:
            image = self.transform(image)
        return image, row["sample_id"], row["true_state"], row["true_class"], row["corruption"]


def make_rows(root, size):
    id_list = IMAGENET_DIR / "robustbench" / "data" / "imagenet_test_image_ids.txt"
    listed = id_list.read_text().splitlines()
    mapping = json.loads((IMAGENET_DIR / "robustbench" / "data" / "imagenet_class_to_id_map.json").read_text())
    rows = []
    if len(listed) < 2 * size:
        raise RuntimeError("ImageNet evaluator list is too short for disjoint K/S cohorts")
    for index, relative in enumerate(listed[:size]):
        rows.append({
            "path": root / "ImageNet" / "val" / relative,
            "sample_id": f"K_{index:04d}",
            "true_state": "K",
            "corruption": "none",
            "true_class": mapping[relative.split("/")[0]],
        })
    for index, relative in enumerate(listed[size:2 * size]):
        rows.append({
            "path": root / "ImageNet-C" / CORRUPTION / str(SEVERITY) / relative,
            "sample_id": f"S_{index:04d}",
            "true_state": "S",
            "corruption": f"{CORRUPTION}:{SEVERITY}",
            "true_class": mapping[relative.split("/")[0]],
        })
    unknown_dir = prepare_unknown_subset(root, size)
    for index in range(size):
        rows.append({
            "path": unknown_dir / f"smoke_{index:04d}.JPEG",
            "sample_id": f"U_{index:04d}",
            "true_state": "U",
            "corruption": f"{CORRUPTION}:{SEVERITY}",
            "true_class": -1,
        })
    missing = [str(row["path"]) for row in rows if not row["path"].is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return rows


def build_doco(root, checkpoint):
    model = timm.create_model("vit_base_patch16_224", pretrained=False)
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    local_cfg = default_cfg.clone()
    local_cfg.OPTIM.DOCO_PROMPT_NUM = 8
    local_cfg.OPTIM.METHOD = "AdamW"
    local_cfg.OPTIM.LR = 0.1
    local_cfg.OPTIM.BETA = 0.9
    local_cfg.OPTIM.WD = 0.01
    model = doco.configure_model(model, local_cfg)
    optimizer = setup_optimizer(doco.collect_params(model), local_cfg)
    wrapper = doco.DOCO(
        model,
        optimizer,
        ema_alpha=0.999,
        warmup_step=1,
        gmm_pool_size=512,
        reg_beta=0.5,
        lr=0.1,
    )
    wrapper.obtain_src_stat(str(root), num_samples=8)
    return wrapper


def run_one(wrapper, loader, capture_scores):
    captured = []
    original = wrapper._predict_id_mask

    if capture_scores:
        def capture(ood_scores, device, eligibility=None):
            mask = original(ood_scores, device, eligibility=eligibility)
            captured.append((ood_scores.detach().cpu(), mask.detach().cpu()))
            return mask
        wrapper._predict_id_mask = capture

    rows = []
    outputs = []
    with torch.no_grad():
        for batch_id, (images, sample_ids, true_states, true_classes, corruptions) in enumerate(loader):
            images = images.cuda()
            result = wrapper(images)
            logits = result[0] if isinstance(result, tuple) else result
            if isinstance(result, tuple) and not all(torch.isfinite(value).all() for value in result[:4]):
                raise RuntimeError(f"non-finite DOCO output or loss in batch {batch_id}")
            outputs.append(logits.detach().cpu())
            if capture_scores:
                scores, masks = captured[-1]
                loss_raw = float(result[1].detach().cpu().item()) if isinstance(result, tuple) else 0.0
                loss_new = float(result[2].detach().cpu().item()) if isinstance(result, tuple) else 0.0
                loss_adapt = float(result[3].detach().cpu().item()) if isinstance(result, tuple) else 0.0
                adaptation_executed = bool(masks.sum().item() > 1)
                for index in range(images.shape[0]):
                    rows.append({
                        "sample_id": sample_ids[index],
                        "true_state": true_states[index],
                        "true_class": int(true_classes[index]),
                        "predicted_id": bool(masks[index].item()),
                        "predicted_ood": not bool(masks[index].item()),
                        "predicted_class": int(logits[index].argmax().item()),
                        "native_score": float(scores[index].item()),
                        "corruption": corruptions[index],
                        "batch_id": batch_id,
                        "compensation_applied": adaptation_executed,
                        "loss_raw": loss_raw,
                        "loss_new": loss_new,
                        "loss_adapt": loss_adapt,
                    })
    return torch.cat(outputs), rows


def state_equal(left, right):
    left_state = left.model.state_dict()
    right_state = right.model.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(torch.equal(left_state[key].cpu(), right_state[key].cpu()) for key in left_state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--size", type=int, default=DEFAULT_SMOKE_SIZE)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    root = Path(args.data_root)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    rows = make_rows(root, args.size)
    transform = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor()])
    loader = DataLoader(SmokeDataset(rows, transform), batch_size=args.batch_size, shuffle=False, num_workers=0)

    observed = build_doco(root, checkpoint)
    reference = copy.deepcopy(observed)
    observed_output, diagnostics = run_one(observed, loader, capture_scores=True)
    reference_output, _ = run_one(reference, loader, capture_scores=False)

    predictions_equal = torch.equal(observed_output, reference_output)
    states_equal = state_equal(observed, reference)
    if not predictions_equal or not states_equal:
        raise RuntimeError(f"diagnostic invariance failed: predictions={predictions_equal}, state={states_equal}")

    with (output_dir / "sample_manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "true_state", "true_class", "path", "corruption"])
        writer.writeheader()
        writer.writerows({
            "sample_id": row["sample_id"],
            "true_state": row["true_state"],
            "true_class": row["true_class"],
            "path": str(row["path"]),
            "corruption": row["corruption"],
        } for row in rows)

    with (output_dir / "per_sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)

    state_by_name = {state: [row for row in diagnostics if row["true_state"] == state] for state in "KSU"}
    s_rows, u_rows = state_by_name["S"], state_by_name["U"]
    fr_s = sum(row["predicted_ood"] for row in s_rows) / len(s_rows)
    fa_u = sum(row["predicted_id"] for row in u_rows) / len(u_rows)
    auroc_s_u = roc_auc_score(
        [0 if row["true_state"] == "S" else 1 for row in s_rows + u_rows],
        [row["native_score"] for row in s_rows + u_rows],
    )
    fpr, tpr, _ = roc_curve(
        [0 if row["true_state"] == "S" else 1 for row in s_rows + u_rows],
        [row["native_score"] for row in s_rows + u_rows],
    )
    fpr95 = float(np.min(fpr[tpr >= 0.95])) if np.any(tpr >= 0.95) else 1.0
    confusion = {
        state: {
            "predicted_id": sum(row["predicted_id"] for row in state_by_name[state]),
            "predicted_ood": sum(row["predicted_ood"] for row in state_by_name[state]),
        }
        for state in "KSU"
    }
    class_errors = {}
    for state in "KS":
        for true_class in sorted({row["true_class"] for row in state_by_name[state]}):
            class_rows = [row for row in state_by_name[state] if row["true_class"] == true_class]
            class_errors[str(true_class)] = {
                "samples": len(class_rows),
                "classification_errors": sum(row["predicted_class"] != true_class for row in class_rows),
            }
    adaptation_executed = any(row["compensation_applied"] for row in diagnostics)
    result = {
        "run_label": "DIAGNOSTIC",
        "smoke": "PASS",
        "cohort_counts": {state: len(values) for state, values in state_by_name.items()},
        "FR_S": fr_s,
        "FA_U": fa_u,
        "AUROC_S_U": auroc_s_u,
        "FPR95_S_U": fpr95,
        "confusion_matrix_true_state_by_predicted_state": confusion,
        "class_wise_errors": class_errors,
        "native_adaptation_executed": adaptation_executed,
        "native_id_ood_split_executed": True,
        "source_statistics_samples": 8,
        "adaptation_steps": 1,
        "diagnostic_predictions_equal": predictions_equal,
        "diagnostic_model_state_equal": states_equal,
        "corruption": f"{CORRUPTION}:{SEVERITY}",
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    report = [
        "# DOCO K/S/U Diagnostic",
        "",
        "Run label: **DIAGNOSTIC**, not full reproduction.",
        "",
        "Native DOCO path: `DOCO.forward` performed routing, KMeans ID/OOD splitting, and prompt adaptation for predicted ID samples.",
        "Source statistics used 8 entropy-filtered ImageNet train samples and adaptation used 1 step; paper/default benchmark settings are therefore not reproduced.",
        "",
        f"Cohorts: K={len(state_by_name['K'])}, S={len(s_rows)}, U={len(u_rows)}.",
        f"Metrics: AUROC S/U={auroc_s_u:.6f}, FR_S={fr_s:.6f}, FA_U={fa_u:.6f}, FPR95 S/U={fpr95:.6f}.",
        f"Diagnostic invariance: predictions_equal={predictions_equal}, model_state_equal={states_equal}.",
        "",
        "Available compensation evidence is batch-level `compensation_applied`, `loss_raw`, `loss_new`, and `loss_adapt`; no per-sample compensated feature/logit or delta score is exposed by native DOCO.",
    ]
    (output_dir / "diagnostic_report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
