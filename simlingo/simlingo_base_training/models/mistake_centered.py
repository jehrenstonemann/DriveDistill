from typing import NamedTuple, Optional

import torch
from torch import Tensor


class MistakeCenteredLoss(NamedTuple):
    loss: Tensor
    accepted: Tensor
    weights: Tensor


def per_sample_waypoint_l1(student: Tensor, teacher: Tensor, name: str) -> Tensor:
    """Return aligned per-sample L1 errors without resampling coordinate sequences."""
    if student.shape != teacher.shape:
        raise ValueError(
            f"{name} target shape mismatch: student={tuple(student.shape)}, "
            f"teacher={tuple(teacher.shape)}"
        )
    if student.ndim < 2:
        raise ValueError(f"{name} waypoints must include batch and coordinate dimensions.")
    if not torch.isfinite(teacher).all():
        raise ValueError(f"{name} teacher targets contain non-finite values.")
    return (student - teacher).abs().flatten(start_dim=1).mean(dim=1)


def project_to_relative_l2_trust_region_(
    parameter: Tensor,
    anchor: Tensor,
    max_relative_drift: float,
) -> Tensor:
    """Project a parameter in place onto an L2 ball around its baseline value."""
    if parameter.shape != anchor.shape:
        raise ValueError("parameter and anchor must have identical shapes.")
    if max_relative_drift < 0:
        raise ValueError("max_relative_drift must be non-negative.")
    with torch.no_grad():
        delta = parameter - anchor
        maximum = max_relative_drift * anchor.norm().clamp_min(1e-6)
        delta_norm = delta.norm()
        if delta_norm > maximum:
            parameter.copy_(anchor + delta * (maximum / delta_norm))
    return parameter


def teacher_correction_required(
    waypoint_weight: float,
    on_policy_only: bool,
    is_on_policy: Optional[Tensor],
) -> bool:
    """Return whether this batch can contribute a teacher waypoint correction."""
    if waypoint_weight <= 0:
        return False
    if not on_policy_only or is_on_policy is None:
        return True
    return bool(is_on_policy.bool().any().item())


def mistake_centered_waypoint_loss(
    waypoint_error: Tensor,
    is_on_policy: Optional[Tensor],
    mistake_threshold: float,
    normalize_by_batch: bool = True,
    error_scale: float = 0.0,
    error_normalizer: float = 1.0,
    max_weight: float = 1.0,
) -> MistakeCenteredLoss:
    """Apply teacher correction only to on-policy disagreements above a threshold."""
    if waypoint_error.ndim != 1:
        raise ValueError("waypoint_error must contain one scalar per batch item.")
    if mistake_threshold < 0:
        raise ValueError("mistake_threshold must be non-negative.")
    if error_scale < 0:
        raise ValueError("error_scale must be non-negative.")
    if error_normalizer <= 0:
        raise ValueError("error_normalizer must be positive.")
    if max_weight < 1:
        raise ValueError("max_weight must be at least 1.")

    if is_on_policy is None:
        on_policy = torch.ones_like(waypoint_error, dtype=torch.bool)
    else:
        if is_on_policy.numel() != waypoint_error.numel():
            raise ValueError("is_on_policy must contain one value per batch item.")
        on_policy = is_on_policy.to(device=waypoint_error.device, dtype=torch.bool).reshape_as(
            waypoint_error
        )

    accepted = on_policy & (waypoint_error.detach() >= mistake_threshold)
    weights = accepted.to(dtype=waypoint_error.dtype)
    if error_scale > 0:
        disagreement_weight = 1.0 + error_scale * (
            waypoint_error.detach() / error_normalizer
        )
        weights = weights * disagreement_weight.clamp(max=max_weight)

    if normalize_by_batch:
        denominator = waypoint_error.new_tensor(max(waypoint_error.numel(), 1))
    else:
        denominator = weights.sum().clamp_min(1.0)

    return MistakeCenteredLoss(
        loss=(waypoint_error * weights).sum() / denominator,
        accepted=accepted,
        weights=weights,
    )
