try:
    from ..qwen_config import get_eagle3_spec
except ImportError:
    from qwen_config import get_eagle3_spec

def resolve_speculative_config(model_size: str) -> dict:
    return get_eagle3_spec(model_size)
