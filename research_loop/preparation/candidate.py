def normalize_editable_positions(payload, *, sequence_length, expected_count):
    if not isinstance(payload, list) or any(type(p) is not int for p in payload):
        raise ValueError("editable positions must be integers")
    if len(payload) != expected_count or len(set(payload)) != expected_count:
        raise ValueError("editable position count or uniqueness mismatch")
    if any(not 0 <= p < sequence_length for p in payload):
        raise ValueError("editable position outside sequence")
    return tuple(sorted(payload))
