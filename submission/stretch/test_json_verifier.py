"""Tests for Bonus S3: strict JSON verifier blocking duplicate keys, bool, and wrong values."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('  {"net_quantity": -24}\n', "-24"),
        ('{"net_quantity": 0}', "0"),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_net_quantity_json(text) == int(answer)
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 999, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_blocks_duplicate_keys(text, answer):
    assert parse_net_quantity_json(text, allow_extra_keys=True) is None
    assert verify_json_net_quantity(text, answer) == 0.0
    assert verify_json_net_quantity(text, answer, allow_extra_keys=True) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_blocks_bool_values(text, answer):
    assert parse_net_quantity_json(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),           # wrong integer
        ('{"net_quantity": 12.0}', "12", False),         # float instead of int
        ('{"net_quantity": "12"}', "12", False),         # string instead of int
        ('{"net_quantity": null}', "0", False),          # null
        ('{"net_quantity": NaN}', "0", False),           # non-standard JSON constant
        ('{"net_quantity": 12}', "12", True),            # truncated flag
        ('{"net_quantity": 12', "12", False),            # malformed / cut-off JSON
        ('[12]', "12", False),                           # non-object root
        ('{"net_quantity": 12} extra', "12", False),     # trailing text
        ('```json\n{"net_quantity": 12}\n```', "12", False),  # markdown fence
        ('{"net_quantity": 12, "guess": 13}', "12", False),   # extra key rejected by default
        ('{"total": 12}', "12", False),                  # missing net_quantity key
        ('{"net_quantity": 12}', "012", False),          # non-canonical answer
    ],
)
def test_blocks_wrong_types_and_values(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
