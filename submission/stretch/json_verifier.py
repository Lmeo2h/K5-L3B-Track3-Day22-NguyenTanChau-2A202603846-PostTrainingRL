"""Bonus S3: Strict JSON verifier for `net_quantity` outputs.

Blocks common JSON reward-hacking vectors:
- Duplicate object keys (e.g. `{"net_quantity": 999, "net_quantity": 12}`)
- Boolean values (`true`/`false`, since `isinstance(True, int)` is True in Python)
- Float, string, null, NaN/Infinity values
- Extra unrequested keys, non-object JSON roots, trailing text, and truncated completions
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def parse_net_quantity_json(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a strict JSON object containing an integer `net_quantity` field.

    Returns the integer value or None if the JSON contract is violated.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError):
        return None

    if not isinstance(parsed, dict):
        return None
    if "net_quantity" not in parsed:
        return None
    if not allow_extra_keys and set(parsed.keys()) != {"net_quantity"}:
        return None

    value = parsed["net_quantity"]
    # Reject bool explicitly because bool is a subclass of int in Python.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Verify a JSON completion against canonical integer string `answer`.

    Returns 1.0 iff completion is non-truncated, satisfies the strict JSON
    contract for `net_quantity`, and matches `answer`; otherwise 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated:
        return 0.0
    if _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0

    value = parse_net_quantity_json(text, allow_extra_keys=allow_extra_keys)
    if value is None:
        return 0.0
    try:
        return 1.0 if str(value) == answer else 0.0
    except ValueError:
        return 0.0
