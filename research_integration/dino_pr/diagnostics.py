"""Non-mutating raw-head parity and prompt-response diagnostics (CPU or CUDA)."""
import math

import torch


@torch.no_grad()
def check_raw_head_parity(model, images, atol=1e-5):
    """Independent official dict path; zero prompt tokens != absence of prompts."""
    ref = model.backbone.forward_features(images)
    vector = torch.cat((ref["x_norm_clstoken"], ref["x_norm_patchtokens"].mean(1)), 1)
    reference = model.vit.head(vector)
    actual = model.forward_source_only(images)
    error = (reference - actual).abs().max().item()
    torch.testing.assert_close(actual, reference, rtol=0, atol=atol)
    return {"max_abs_logit_difference": error, "atol": atol, "passed": True}


def prompt_response(model, images, epsilon=1e-2):
    """Dimension-normalized finite difference and autograd directional response.

    Does not step optimizer or write .grad. Local RNG leaves native RNG untouched.
    This diagnoses sensitivity; low sensitivity alone does NOT prove inert adaptation.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    old = model.prompts.detach().clone()
    generator = torch.Generator(device="cpu").manual_seed(1729)
    direction = torch.randn(old.shape, generator=generator).to(old)
    direction = direction / direction.norm()
    try:
        with torch.enable_grad():
            features = model.forward_features(images)[:, 0]
            weights = torch.linspace(-1, 1, features.shape[1], device=features.device)
            objective = (features * weights).mean()
            gradient, = torch.autograd.grad(objective, model.prompts)
        reference = features.detach()
        with torch.no_grad():
            model.prompts.copy_(old + epsilon * direction)
            changed = model.forward_features(images)[:, 0]
            rms_response = (changed - reference).norm().item() / math.sqrt(reference.numel()) / epsilon
    finally:
        with torch.no_grad():
            model.prompts.copy_(old)
    if not torch.isfinite(gradient).all() or not math.isfinite(rms_response):
        raise ValueError("Nonfinite prompt response")
    return {"prompt_gradient_norm": gradient.norm().item(), "response_rms_per_unit_prompt": rms_response,
            "epsilon": epsilon, "feature_dim": reference.shape[1]}
