"""Strict JSON decoding for the Python/Node harness wire boundary."""

from __future__ import annotations

import json
import math
from typing import Any


_MAX_FRAME_BYTES = 1024 * 1024
_MAX_SAFE_INTEGER = 2**53 - 1


def parse_strict_json(text: str) -> Any:
    if len(text.encode("utf-8")) > _MAX_FRAME_BYTES:
        raise ValueError("JSON frame exceeds 1 MiB")

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key")
            result[key] = value
        return result

    def integer(raw: str) -> int:
        value = int(raw)
        if abs(value) > _MAX_SAFE_INTEGER:
            raise ValueError("JSON integer exceeds exact range")
        return value

    def decimal(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value) or (value.is_integer() and abs(value) > _MAX_SAFE_INTEGER):
            raise ValueError("JSON number is not finite or exceeds exact integer range")
        return value

    def constant(raw: str) -> None:
        raise ValueError(f"invalid JSON constant: {raw}")

    return json.loads(
        text,
        object_pairs_hook=object_pairs,
        parse_int=integer,
        parse_float=decimal,
        parse_constant=constant,
    )
