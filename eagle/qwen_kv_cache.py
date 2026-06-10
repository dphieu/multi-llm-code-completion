from __future__ import annotations

import inspect
from typing import Optional

import torch
from transformers.cache_utils import Cache


class KVCacheTensor:
    def __init__(self, data: torch.Tensor, current_length: torch.Tensor):
        self.data = data
        self.current_length = current_length

    @property
    def shape(self):
        return (
            self.data.shape[0],
            self.data.shape[1],
            self.current_length.item(),
            self.data.shape[3],
        )

    def narrow_prefix(self) -> torch.Tensor:
        return torch.narrow(self.data, 2, 0, int(self.current_length.item()))

    def cat(self, tensor: torch.Tensor, dim: int = 2) -> torch.Tensor:
        start = int(self.current_length.item())
        dst = self.data.narrow(dim, start, tensor.shape[dim])
        dst.copy_(tensor)
        self.current_length.add_(tensor.shape[dim])
        return self.narrow_prefix()

    def copy(self, indices: torch.Tensor, prev_length: int, dim: int = 2):
        tgt = self.data.index_select(dim, indices)
        dst = self.data.narrow(dim, prev_length, tgt.shape[dim])
        dst.copy_(tgt, non_blocking=True)
        self.current_length.fill_(prev_length + tgt.shape[dim])

    def reset(self):
        self.current_length.zero_()


class QwenKVCache(Cache):
    is_compileable = False

    def __init__(self, model, max_length: int = 4096, batch_size: int = 1):
        self._init_cache_base()
        config = model.config
        head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

        self.max_length = max_length
        self.batch_size = batch_size
        self.key_cache = []
        self.value_cache = []
        self._current_lengths = []

        for layer_idx in range(config.num_hidden_layers):
            layer = model.model.layers[layer_idx]
            device = layer.self_attn.q_proj.weight.device
            key_data = torch.zeros(
                batch_size,
                config.num_key_value_heads,
                max_length,
                head_dim,
                device=device,
                dtype=model.dtype,
            )
            value_data = torch.zeros_like(key_data)
            key_len = torch.zeros((), dtype=torch.long, device="cpu")
            value_len = torch.zeros((), dtype=torch.long, device="cpu")
            self.key_cache.append(KVCacheTensor(key_data, key_len))
            self.value_cache.append(KVCacheTensor(value_data, value_len))
            self._current_lengths.append((key_len, value_len))

    def _init_cache_base(self):
        """Support both old and new `transformers` Cache constructor contracts."""
        try:
            params = inspect.signature(Cache.__init__).parameters
        except (TypeError, ValueError):
            params = {}

        if "layers" in params or "layer_class_to_replicate" in params:
            super().__init__(layers=[])
            if not hasattr(self, "layers"):
                self.layers = []
            return

        try:
            super().__init__()
        except ValueError as exc:
            if "exactly one of `layers` or `layer_class_to_replicate`" not in str(exc):
                raise
            super().__init__(layers=[])
            if not hasattr(self, "layers"):
                self.layers = []

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict] = None,
    ):
        if layer_idx == 0 and hasattr(self, "_seen_tokens"):
            self._seen_tokens += key_states.shape[2]
        key_out = self.key_cache[layer_idx].cat(key_states)
        value_out = self.value_cache[layer_idx].cat(value_states)
        return key_out, value_out

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        if layer_idx is None:
            layer_idx = 0
        return int(self.key_cache[layer_idx].current_length.item())

    def get_max_cache_shape(self) -> Optional[int]:
        return self.max_length

    def crop(self, max_length: int):
        for key_cache, value_cache in zip(self.key_cache, self.value_cache):
            key_cache.current_length.fill_(max_length)
            value_cache.current_length.fill_(max_length)
        if hasattr(self, "_seen_tokens"):
            self._seen_tokens = max_length
        return self

    def reset(self):
        for key_cache, value_cache in zip(self.key_cache, self.value_cache):
            key_cache.reset()
            value_cache.reset()
        if hasattr(self, "_seen_tokens"):
            self._seen_tokens = 0

    def copy_branch(self, select_indices: torch.Tensor, prev_length: int):
        for key_cache, value_cache in zip(self.key_cache, self.value_cache):
            key_cache.copy(select_indices.to(key_cache.data.device), prev_length)
            value_cache.copy(select_indices.to(value_cache.data.device), prev_length)
        if hasattr(self, "_seen_tokens"):
            self._seen_tokens = prev_length + int(select_indices.numel())
