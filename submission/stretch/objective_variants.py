"""Bonus S4: Policy-objective variants (Dr. GRPO and GSPO sequence-level IS).

Implements two post-GRPO objective variants in pure Python stdlib:
1. Dr. GRPO (Liu et al., 2025):
   - Unscaled group advantages `A_i = r_i - mean(r_group)` to remove difficulty bias
     introduced by dividing by `std_group`.
   - Fixed-constant loss normalization `sum(masked_token_losses) / (N * max_len)`
     to remove both per-response length bias (GRPO) and dynamic batch-length scaling.
2. GSPO / Sequence-Level Importance Sampling (Zheng et al., 2025):
   - Length-normalized geometric-mean sequence ratio
     `s_i = exp((1 / |o_i|) * sum_{t in o_i} (log pi_theta(y_t) - log pi_old(y_t)))`
   - Clipped surrogate objective applied at the sequence level instead of per token.
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Return Dr. GRPO unscaled advantages (r_i - mean_g) and zero-std group fraction."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Aggregate token losses with Dr. GRPO fixed denominator `len(batch) * max_len`."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive int.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length.")
    if not per_token:
        return 0.0

    total = 0.0
    for row_t, row_m in zip(per_token, mask, strict=True):
        if not isinstance(row_t, list) or not isinstance(row_m, list) or len(row_t) != len(row_m):
            raise ValueError("Each row of per_token and mask must be lists of equal length.")
        for tok, m in zip(row_t, row_m, strict=True):
            if not _is_finite_number(tok):
                raise ValueError("Token losses must be finite numbers.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask entries must be int 0 or 1.")
            if m == 1:
                total += float(tok)
    return float(total / (len(per_token) * max_len))


def sequence_importance_ratio(log_ratios: list[float], mask: list[int]) -> float:
    """Compute GSPO length-normalized sequence importance ratio exp(mean_t(log_ratio_t))."""
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or len(log_ratios) != len(mask):
        raise ValueError("log_ratios and mask must be lists of equal length.")
    kept: list[float] = []
    for lr, m in zip(log_ratios, mask, strict=True):
        if not _is_finite_number(lr):
            raise ValueError("log_ratios must contain finite numbers.")
        if type(m) is not int or m not in (0, 1):
            raise ValueError("mask must contain int 0 or 1.")
        if m == 1:
            kept.append(float(lr))
    if not kept:
        return 1.0
    return float(math.exp(sum(kept) / len(kept)))


def sequence_clipped_loss(
    log_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Compute GSPO sequence-level clipped surrogate loss for a single completion."""
    if not any(m == 1 for m in mask):
        # Validate inputs even on all-zero mask.
        sequence_importance_ratio(log_ratios, mask)
        clipped_token_loss(1.0, adv, eps_low, eps_high)
        return 0.0
    seq_ratio = sequence_importance_ratio(log_ratios, mask)
    return clipped_token_loss(seq_ratio, adv, eps_low, eps_high)


def compare_token_vs_sequence_is(
    log_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> dict[str, float]:
    """Compare mean token-level clipped loss vs GSPO sequence-level clipped loss."""
    seq_ratio = sequence_importance_ratio(log_ratios, mask)
    seq_loss = sequence_clipped_loss(log_ratios, mask, adv, eps_low, eps_high)
    token_losses = [
        clipped_token_loss(math.exp(lr), adv, eps_low, eps_high)
        for lr, m in zip(log_ratios, mask, strict=True)
        if m == 1
    ]
    token_mean_loss = float(sum(token_losses) / len(token_losses)) if token_losses else 0.0
    return {
        "sequence_ratio": seq_ratio,
        "sequence_loss": seq_loss,
        "token_mean_loss": token_mean_loss,
    }
