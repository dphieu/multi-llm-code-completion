from typing import Any

try:
    from ..qwen_kv_cache import QwenKVCache
except ImportError:
    from qwen_kv_cache import QwenKVCache

def initialize_past_key_values(model: Any, max_length: int = 4096, batch_size: int = 1) -> QwenKVCache:
    if hasattr(model, "base_model") and hasattr(model.base_model, "base_model"):
        target_model = model.base_model.base_model
    elif hasattr(model, "base_model"):
        target_model = model.base_model
    else:
        target_model = model
    return QwenKVCache(target_model, max_length=max_length, batch_size=batch_size)
