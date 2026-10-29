"""Pure USAC controller primitives.

This module intentionally contains no repository/model imports so set geometry,
the fresh-state AdamW preview, and the frozen decision rule can be unit-tested on
CPU without constructing an ImageNet model.
"""
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch


@dataclass
class USACConfig:
    beta_expanded: float = 0.25
    agreement_threshold: float = 0.5
    transfer_tolerance: float = 0.0
    trust_radius: float = 0.1
    min_hypothesis_size: int = 2
    adam_lr: float = 0.1
    adam_weight_decay: float = 0.01
    adam_eps: float = 1e-8


@dataclass
class MembershipSets:
    strict: torch.Tensor
    native: torch.Tensor
    expanded: torch.Tensor
    c_id: float
    c_ood: float
    boundary: float
    degenerate: bool
    reason: str


@dataclass
class Decision:
    action: str
    chosen: Optional[str]
    reason: str


def _finite_scalar(value: float) -> bool:
    return bool(torch.isfinite(torch.tensor(value)))


def build_membership_sets(
    scores: torch.Tensor,
    c_id: float,
    c_ood: float,
    native: torch.Tensor,
    config: USACConfig = USACConfig(),
) -> MembershipSets:
    """Build the frozen S/N/E masks from one native KMeans fit.

    `native` is accepted from DOCO's original `_predict_id_mask`; it is not
    recomputed from scores. This preserves native routing even for duplicate or
    numerically tied scores. The score thresholds are only used for S/E.
    """
    scores = scores.detach()
    native = native.detach().bool()
    if scores.ndim != 1 or native.ndim != 1 or scores.shape != native.shape:
        raise ValueError("scores and native mask must be aligned 1-D tensors")
    boundary = (float(c_id) + float(c_ood)) / 2.0
    finite = _finite_scalar(float(c_id)) and _finite_scalar(float(c_ood))
    separation = float(c_ood) - float(c_id)
    if not finite or not _finite_scalar(separation) or separation <= 1e-12:
        # There is no meaningful boundary band. Preserve the native mask and
        # make the controller explicitly fall back to native-only handling.
        return MembershipSets(native.clone(), native.clone(), native.clone(),
                              float(c_id), float(c_ood), boundary, True,
                              "degenerate_kmeans_separation")

    strict = scores <= float(c_id)
    expanded = scores <= boundary + config.beta_expanded * separation
    # Native KMeans is authoritative for N. S/E must be nested around it.
    strict = strict & native
    expanded = expanded | native
    if torch.any(strict & ~native) or torch.any(native & ~expanded):
        raise AssertionError("USAC membership nesting violated")
    return MembershipSets(strict, native.clone(), expanded,
                          float(c_id), float(c_ood), boundary, False, "ok")


def adamw_first_step_direction(
    grad: torch.Tensor,
    prompt: torch.Tensor,
    config: USACConfig = USACConfig(),
) -> torch.Tensor:
    """Return d such that the exact fresh AdamW candidate is `prompt + lr*d`.

    AdamW is rebuilt per DOCO refine batch, so m=v=0 before this first step. The
    bias-corrected moments are therefore grad and grad^2. Decoupled weight decay
    contributes `-lr*wd*prompt`, and the adaptive contribution is
    `-lr*grad/(abs(grad)+eps)`.
    """
    if grad.shape != prompt.shape:
        raise ValueError("gradient and prompt shapes differ")
    return -(grad / (grad.abs() + config.adam_eps)
             + config.adam_weight_decay * prompt)


def adamw_first_step_apply(
    prompt: torch.Tensor,
    grad: torch.Tensor,
    config: USACConfig = USACConfig(),
) -> torch.Tensor:
    return prompt + config.adam_lr * adamw_first_step_direction(grad, prompt, config)


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().reshape(-1).float()
    bf = b.detach().reshape(-1).float()
    an = torch.linalg.vector_norm(af)
    bn = torch.linalg.vector_norm(bf)
    if float(an) == 0.0 or float(bn) == 0.0:
        return float("nan")
    return float(torch.dot(af, bf) / (an * bn))


def _positive(value: Optional[float], tolerance: float = 0.0) -> bool:
    return value is not None and _finite_scalar(value) and value > tolerance


def decide(
    agreement: Optional[float],
    transfers: Dict[Tuple[str, str], float],
    sizes: Dict[str, int],
    config: USACConfig = USACConfig(),
    forced_native: bool = False,
) -> Decision:
    """Frozen USAC action map.

    Degenerate strict/sets-coincide cases are native-only with guards. Nonfinite
    transfer statistics abstain. `forced_native` is test-only and is used to
    establish M0 equivalence; it does not enter normal runtime decisions.
    """
    if forced_native:
        return Decision("NATIVE_STEP", "native", "forced_native_test")
    if sizes.get("native", 0) <= 1:
        return Decision("ABSTAIN", None, "native_too_small")
    if sizes.get("strict", 0) < config.min_hypothesis_size:
        return Decision("NATIVE_STEP", "native", "degenerate_strict")
    if sizes.get("expanded", 0) == sizes.get("native", 0):
        return Decision("NATIVE_STEP", "native", "no_boundary_band")
    if agreement is None or not _finite_scalar(agreement):
        return Decision("ABSTAIN", None, "nonfinite_agreement")
    required = (("native", "native"), ("native", "strict"),
                ("native", "expanded"))
    if agreement >= config.agreement_threshold:
        if (_positive(transfers.get(("native", "native"))) and
                transfers.get(("native", "strict"), float("nan")) >= -config.transfer_tolerance and
                transfers.get(("native", "expanded"), float("nan")) >= -config.transfer_tolerance):
            return Decision("NATIVE_STEP", "native", "agreement_and_transfer")
    else:
        if (_positive(transfers.get(("strict", "strict"))) and
                transfers.get(("strict", "native"), float("nan")) >= 0.0):
            return Decision("STRICT_STEP", "strict", "disagreement_strict_transfer")
    if any(key not in transfers or not _finite_scalar(transfers[key])
           for key in required):
        return Decision("ABSTAIN", None, "nonfinite_transfer")
    return Decision("ABSTAIN", None, "transfer_gate_failed")


def apply_trust_region(
    prompt: torch.Tensor,
    step: torch.Tensor,
    config: USACConfig = USACConfig(),
) -> Tuple[torch.Tensor, bool]:
    """Clip a proposed prompt delta to the frozen relative trust radius."""
    p_norm = torch.linalg.vector_norm(prompt.detach().float())
    s_norm = torch.linalg.vector_norm(step.detach().float())
    limit = config.trust_radius * p_norm
    if float(s_norm) <= float(limit) or float(s_norm) == 0.0:
        return step, False
    return step * (limit / s_norm), True
