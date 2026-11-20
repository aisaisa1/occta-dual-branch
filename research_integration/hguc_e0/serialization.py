"""Strict, atomic JSON for E0 diagnostics and failure records."""
import json
import math
from pathlib import Path

import numpy as np


def json_value(value):
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number is not a measured result")
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        converted = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON object key must be text: {type(key).__name__}")
            converted[str(key)] = json_value(item)
        return converted
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def report(path, data):
    path = Path(path)
    payload = json.dumps(json_value(data), indent=2, allow_nan=False) + "\n"
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def report_failure(path, previous, error):
    """Exception reporting must work even if previous contains invalid values."""
    safe = {"status": "BLOCKED", "phase": str(previous.get("phase", "unknown")),
            "blocker": f"{type(error).__name__}: {error}",
            "completed_arms": int(previous.get("completed_arms", 0))}
    try:
        safe["last_valid_report"] = json_value(previous)
    except (TypeError, ValueError):
        safe["last_valid_report"] = "omitted: prior payload failed strict serialization"
    report(path, safe)
