"""Small config, path and token-usage helpers shared across modules."""

import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_config(config_path):
    """Load JSON configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_config_value(config: Any, key: str, default: Any = None) -> Any:
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _resolve_project_path(project_root: Path, configured_path: str) -> Path:
    path = Path(configured_path)
    if not path.is_absolute():
        path = project_root / path
    return path


def add_usage(total: Optional[Dict[str, int]], usage: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """Sum per-call token usage (prompt, cached, completion, reasoning, latency) -- the client's ``last_usage``."""
    if not usage:
        return total
    total = dict(total or {})
    for key, value in usage.items():
        if value is not None:
            total[key] = total.get(key, 0) + int(value)
    return total
