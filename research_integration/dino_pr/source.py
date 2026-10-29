"""Pinned candidate-order source moments, not an extra classifier training step."""
import math

import torch


@torch.no_grad()
def compute_source_statistics(model, batches, count=300):
    """batches yields (preprocessed images, unique sample IDs), no target labels.

    Same native entropy filter and unbiased std_mean; stop after first count accepted.
    Accepted identities can differ between backbones even with the same candidates.
    Insufficient acceptance is a blocker, never a reason to relax the filter silently.
    """
    if count < 2:
        raise ValueError("At least two accepted source examples are required")
    device = model.prompts.device
    old_mode = model.training
    selected, selected_ids, seen = [], [], set()
    examined = 0
    try:
        model.eval()
        for images, sample_ids in batches:
            if len(sample_ids) != len(images) or any(s in seen for s in sample_ids) or len(set(sample_ids)) != len(sample_ids):
                raise ValueError("Source candidates must have unique aligned IDs")
            seen.update(sample_ids)
            examined += len(images)
            features = model.forward_raw_features(images.to(device))
            logits = model.vit.forward_head(features)
            entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
            if not torch.isfinite(features).all() or not torch.isfinite(entropy).all():
                raise ValueError("Nonfinite source features/logits")
            indices = (entropy < math.log(1000) / 2 - 1).nonzero().flatten()
            remaining = count - len(selected_ids)
            indices = indices[:remaining]
            if len(indices):
                selected.append(features[indices, 0].cpu())
                selected_ids.extend(sample_ids[i] for i in indices.cpu().tolist())
            if len(selected_ids) == count:
                break
    finally:
        model.train(old_mode)
    if len(selected_ids) < count:
        raise ValueError(f"Only {len(selected_ids)}/{count} source samples passed native entropy filter")
    moments = torch.std_mean(torch.cat(selected), dim=0)
    return moments, {"candidate_count_examined": examined, "accepted_count": count,
                     "selected_ids": selected_ids, "space": "raw_cls_plus_real_patch_mean_1536",
                     "entropy_threshold": math.log(1000) / 2 - 1,
                     "correction": 1, "order": "pinned candidates; accepted set is model-dependent"}
