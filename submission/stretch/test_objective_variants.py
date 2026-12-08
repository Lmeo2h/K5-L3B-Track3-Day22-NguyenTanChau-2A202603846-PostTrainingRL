"""Hand-worked analytical tests for Bonus S4 (Dr. GRPO and GSPO sequence-level IS)."""

import math
import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import (
    compare_token_vs_sequence_is,
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_clipped_loss,
    sequence_importance_ratio,
)


def test_dr_grpo_removes_std_difficulty_bias():
    """Compare GRPO (std-scaled) vs Dr. GRPO (unscaled) on easy vs balanced groups.

    Group A (balanced, 2/4 correct): rewards = [1, 1, 0, 0]
      - mean = 0.5, sample std = sqrt(1/3) ≈ 0.57735
      - GRPO advantage magnitude: 0.5 / (sqrt(1/3) + 1e-4) ≈ 0.86588
      - Dr. GRPO advantage magnitude: 0.5
    Group B (hard, 1/4 correct): rewards = [1, 0, 0, 0]
      - mean = 0.25, sample std = 0.5
      - GRPO positive advantage: 0.75 / (0.5 + 1e-4) ≈ 1.49970 (amplified by small std!)
      - Dr. GRPO positive advantage: 0.75 (unscaled)
    """
    rewards = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    grpo_adv, grpo_zero = group_advantages(rewards, G=4, scale="group")
    dr_adv, dr_zero = dr_grpo_advantages(rewards, G=4)

    assert grpo_zero == 0.0 and dr_zero == 0.0
    assert dr_adv == pytest.approx([0.5, 0.5, -0.5, -0.5, 0.75, -0.25, -0.25, -0.25])
    # In GRPO, the low-std group (1/4 correct) gets a larger ratio of amplification (1/std = 2.0)
    # than the balanced group (1/std ≈ 1.732), whereas Dr. GRPO keeps raw centered rewards.
    assert grpo_adv[4] / dr_adv[4] > grpo_adv[0] / dr_adv[0]


def test_dr_grpo_fixed_length_normalization_hand_calculation():
    """Hand-worked comparison of GRPO vs DAPO vs Dr. GRPO loss aggregation.

    Batch of 2 completions (max_len = 4):
      - Completion 1 (short, 1 token, loss -1.0): [-1.0], mask [1]
      - Completion 2 (long, 3 valid tokens + 1 masked, loss +1.0 each): [1.0, 1.0, 1.0, 9.0], mask [1, 1, 1, 0]

    Analytical values:
      - GRPO:   ((-1/1) + (3/3)) / 2 = (-1 + 1) / 2 = 0.0
      - DAPO:   (-1 + 1 + 1 + 1) / (1 + 3) = 2 / 4 = 0.5
      - Dr.GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    """
    per_token = [[-1.0], [1.0, 1.0, 1.0, 9.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_gspo_sequence_level_is_hand_calculation():
    """Hand-worked comparison of token-level IS vs GSPO sequence-level IS.

    Suppose a 2-token completion has token ratios r_1 = 2.0 (log r_1 = ln 2)
    and r_2 = 0.5 (log r_2 = -ln 2), with advantage A = +1.0 and clip eps = 0.2:
      - Geometric-mean sequence ratio: s = exp((ln 2 - ln 2) / 2) = exp(0) = 1.0
      - Sequence-level clipped loss: -min(1.0 * 1.0, 1.0 * 1.0) = -1.0
      - Token-level clipped losses:
          token 1: -min(2.0 * 1.0, 1.2 * 1.0) = -1.2 (clipped at upper bound 1.2)
          token 2: -min(0.5 * 1.0, 0.8 * 1.0) = -0.5 (unclipped, smaller than 0.8)
          mean token-level loss = (-1.2 + -0.5) / 2 = -0.85
    Notice token-level clipping asymmetrically dampens the high-ratio token while leaving
    the low-ratio token unclipped, whereas GSPO evaluates the sequence ratio as a whole.
    """
    log_ratios = [math.log(2.0), math.log(0.5), 10.0]
    mask = [1, 1, 0]  # third token is masked padding

    ratio = sequence_importance_ratio(log_ratios, mask)
    assert ratio == pytest.approx(1.0, abs=1e-12)

    comparison = compare_token_vs_sequence_is(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.2)
    assert comparison["sequence_ratio"] == pytest.approx(1.0)
    assert comparison["sequence_loss"] == pytest.approx(-1.0)
    assert comparison["token_mean_loss"] == pytest.approx(-0.85)


def test_gspo_clip_higher_and_empty_mask():
    # Sequence ratio = exp((ln 1.25 + ln 1.25) / 2) = 1.25 with adv = +1.0
    log_ratios = [math.log(1.25), math.log(1.25)]
    mask = [1, 1]
    assert sequence_clipped_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert sequence_clipped_loss(log_ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.25)
    assert sequence_clipped_loss([0.5], [0], adv=1.0) == 0.0
