from pathlib import Path
import json

def load_model_registry(path=None):
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model registry not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("models", data)

def require_model_path(explicit_path, registry, key):
    value = explicit_path or registry.get(key)
    if not value:
        return None
    path = Path(value)
    if not path.exists():
        raise FileNotFoundError(f"Configured {key} model does not exist: {path}")
    return str(path)
