from typing import Optional

import torch

try:
    from ..qwen_engine import Qwen25CoderEAGLE3, load_qwen25_coder_eagle3
except ImportError:
    from qwen_engine import Qwen25CoderEAGLE3, load_qwen25_coder_eagle3

class EaModel(Qwen25CoderEAGLE3):
    @classmethod
    def from_pretrained(
        cls,
        model_size: str,
        base_model_path: Optional[str],
        ea_model_path: str,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        **kwargs,
    ) -> "EaModel":
        model = load_qwen25_coder_eagle3(
            model_size=model_size,
            eagle3_path=ea_model_path,
            base_model_path=base_model_path,
            device_map=device_map,
            torch_dtype=torch_dtype,
            **kwargs,
        )
        model.__class__ = cls
        return model


def load_ea_model(
    model_size: str,
    ea_model_path: str,
    base_model_path: Optional[str] = None,
    device_map: str = "auto",
    torch_dtype: torch.dtype = torch.bfloat16,
    **kwargs,
) -> EaModel:
    return EaModel.from_pretrained(
        model_size=model_size,
        base_model_path=base_model_path,
        ea_model_path=ea_model_path,
        device_map=device_map,
        torch_dtype=torch_dtype,
        **kwargs,
    )
