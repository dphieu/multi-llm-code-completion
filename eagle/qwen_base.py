from typing import Optional

import torch
import torch.nn as nn
from transformers import Qwen2ForCausalLM


class KVQwen25ForCausalLM(nn.Module):
    def __init__(self, base_model: Qwen2ForCausalLM):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.lm_head = base_model.lm_head
        self.dtype = base_model.dtype
        self.tree_mask = None
        self.feature_layer_indices = None

    @classmethod
    def from_pretrained(cls, model_path: str, feature_layer_indices=None, **kwargs):
        base_model = Qwen2ForCausalLM.from_pretrained(model_path, **kwargs)
        model = cls(base_model)
        model.feature_layer_indices = feature_layer_indices
        cls._patch_model_forward(model)
        return model

    @staticmethod
    def _patch_model_forward(model: "KVQwen25ForCausalLM"):
        qwen2_model = model.base_model.model
        original_forward = qwen2_model.forward
        num_layers = model.config.num_hidden_layers
        if model.feature_layer_indices is not None:
            tap_indices = tuple(
                min(num_layers - 1, max(0, int(layer_idx)))
                for layer_idx in model.feature_layer_indices
            )
        else:
            tap_indices = (
                min(num_layers - 1, 2),
                min(num_layers - 1, num_layers // 2),
                max(0, num_layers - 3),
            )

        def _build_tree_attention_mask(self_inner, input_ids, inputs_embeds, attention_mask, past_key_values):
            tree_mask = getattr(self_inner, "tree_mask", None)
            if tree_mask is None:
                return attention_mask

            if attention_mask is not None and attention_mask.dim() == 4:
                return attention_mask

            if input_ids is not None:
                batch_size = input_ids.shape[0]
                seq_len = input_ids.shape[1]
                device = input_ids.device
            else:
                batch_size = inputs_embeds.shape[0]
                seq_len = inputs_embeds.shape[1]
                device = inputs_embeds.device

            past_len = 0
            if past_key_values is not None:
                if hasattr(past_key_values, "get_seq_length"):
                    past_len = int(past_key_values.get_seq_length())
                elif isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
                    layer0 = past_key_values[0]
                    if isinstance(layer0, (list, tuple)) and len(layer0) > 0 and torch.is_tensor(layer0[0]):
                        past_len = int(layer0[0].shape[-2])

            tree_mask_2d = tree_mask[0, 0] if tree_mask.dim() == 4 else tree_mask
            if tree_mask_2d.shape != (seq_len, seq_len):
                raise ValueError(
                    f"tree_mask shape {tuple(tree_mask_2d.shape)} does not match current decode length {(seq_len, seq_len)}"
                )

            dtype = model.lm_head.weight.dtype
            min_val = torch.finfo(dtype).min
            full_mask = torch.full(
                (batch_size, 1, seq_len, past_len + seq_len),
                min_val,
                dtype=dtype,
                device=device,
            )

            if past_len > 0:
                full_mask[:, :, :, :past_len] = 0

            allowed = tree_mask_2d.to(device=device, dtype=torch.bool)
            tree_block = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
            tree_block.masked_fill_(allowed, 0)
            full_mask[:, :, :, past_len:] = tree_block

            if attention_mask is not None and attention_mask.dim() == 2:
                prefix_mask = attention_mask[:, None, None, :].to(device=device, dtype=dtype)
                prefix_mask = (1.0 - prefix_mask) * min_val
                full_mask[:, :, :, : prefix_mask.shape[-1]] = full_mask[:, :, :, : prefix_mask.shape[-1]] + prefix_mask

            return full_mask

        def patched_forward(
            self_inner,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache_position=None,
            **kwargs,
        ):
            output_attentions = (
                output_attentions if output_attentions is not None else self_inner.config.output_attentions
            )
            use_cache = use_cache if use_cache is not None else self_inner.config.use_cache

            call_kwargs = dict(kwargs)
            call_kwargs.pop("output_hidden_states", None)
            call_kwargs.pop("output_attentions", None)
            call_kwargs.pop("return_dict", None)
            call_kwargs.pop("use_cache", None)

            attention_mask = _build_tree_attention_mask(
                self_inner=self_inner,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
            )

            if attention_mask is not None and attention_mask.dim() == 4:
                if cache_position is None:
                    past_len = 0
                    if past_key_values is not None:
                        if hasattr(past_key_values, "get_seq_length"):
                            past_len = past_key_values.get_seq_length()
                        elif isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
                            layer0 = past_key_values[0]
                            if isinstance(layer0, (list, tuple)) and torch.is_tensor(layer0[0]):
                                past_len = layer0[0].shape[-2]
                    seq_len = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
                    cache_position = torch.arange(
                        past_len,
                        past_len + seq_len,
                        device=input_ids.device if input_ids is not None else inputs_embeds.device,
                        dtype=torch.long,
                    )

            captured = {}
            hooks = []
            for layer_idx in tap_indices:
                def _capture_hidden(module, args, idx=layer_idx):
                    captured[idx] = args[0]

                hooks.append(qwen2_model.layers[layer_idx].register_forward_pre_hook(_capture_hidden))

            try:
                result = original_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=False,
                    return_dict=True,
                    cache_position=cache_position,
                    **call_kwargs,
                )
            finally:
                for hook in hooks:
                    hook.remove()

            missing = [idx for idx in tap_indices if idx not in captured]
            if missing:
                raise RuntimeError(f"Missing EAGLE hidden-state taps for layers: {missing}")

            eagle3_hidden = torch.cat([captured[idx] for idx in tap_indices], dim=-1)

            return type(result)(
                last_hidden_state=result.last_hidden_state,
                past_key_values=result.past_key_values,
                hidden_states=(eagle3_hidden,),
                attentions=result.attentions,
            )

        import types

        qwen2_model.forward = types.MethodType(patched_forward, qwen2_model)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        position_ids: Optional[torch.LongTensor] = None,
        output_orig: bool = False,
        use_cache: bool = True,
        **kwargs,
    ):
        call_kwargs = dict(kwargs)
        call_kwargs.pop("output_hidden_states", None)
        call_kwargs.pop("output_attentions", None)
        call_kwargs.pop("return_dict", None)
        call_kwargs.pop("use_cache", None)

        return self.base_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=use_cache,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            **call_kwargs,
        )

    def get_eagle3_hidden(self, outputs) -> torch.Tensor:
        return outputs.hidden_states[0]

    def get_logits(self, outputs) -> torch.Tensor:
        return self.lm_head(outputs.last_hidden_state)

    @property
    def model(self):
        return self.base_model.model

    @property
    def device(self):
        return self.base_model.get_input_embeddings().weight.device
