import json
import math
import heapq
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

try:
    from .qwen_config import EAGLE3Config
    from .qwen_gating import ContextGatingFusion, DeltaContextGatingFusion, ResidualContextGatingFusion
except ImportError:
    from qwen_config import EAGLE3Config
    from qwen_gating import ContextGatingFusion, DeltaContextGatingFusion, ResidualContextGatingFusion

class KVCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.key_cache: List[torch.Tensor] = []
        self.value_cache: List[torch.Tensor] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get(self, layer_idx: int):
        if len(self.key_cache) <= layer_idx:
            return None, None
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    @property
    def seen_tokens(self):
        return self.key_cache[0].shape[2] if self.key_cache else 0

    def clear(self):
        self.key_cache.clear()
        self.value_cache.clear()

def initialize_past_key_values(model):
    kv_cache = KVCache()
    past_key_values = []
    for _ in range(model.config.num_hidden_layers):
        past_key_values.append([kv_cache, kv_cache])
    return kv_cache, past_key_values


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.LongTensor] = None,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if cos.dim() == 2:   # [T, D]
        cos = cos.unsqueeze(0)  # [1, T, D]
    if sin.dim() == 2:
        sin = sin.unsqueeze(0)

    if cos.dim() == 3:   # [B, T, D] -> [B, 1, T, D]
        cos = cos.unsqueeze(1)
    if sin.dim() == 3:
        sin = sin.unsqueeze(1)

    # handle accidental [B, T, 1, D] -> [B, 1, T, D]
    if cos.dim() == 4 and cos.size(2) == 1 and cos.size(1) == q.size(2):
        cos = cos.transpose(1, 2)
    if sin.dim() == 4 and sin.size(2) == 1 and sin.size(1) == q.size(2):
        sin = sin.transpose(1, 2)

    cos = cos.to(dtype=q.dtype, device=q.device)
    sin = sin.to(dtype=q.dtype, device=q.device)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_position_embeddings: int = 131072, base: float = 1000000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len is None:
            seq_len = x.shape[-2]
        inv_freq = self.inv_freq.to(device=x.device)
        t = torch.arange(seq_len, device=x.device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class DraftRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DraftAttention(nn.Module):
    def __init__(self, config: EAGLE3Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings

        input_size = 2 * self.hidden_size
        self.q_proj = nn.Linear(input_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(input_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(input_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = LlamaRotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=config.rope_theta,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        cache_hidden=None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if cache_hidden is not None:
            cache_len = len(cache_hidden[0]) if len(cache_hidden) > 0 else 0
            if position_ids is None:
                position_ids = torch.arange(
                    0,
                    q_len,
                    device=hidden_states.device,
                    dtype=torch.long,
                ).unsqueeze(0).expand(bsz, -1)
            else:
                position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)

            cos, sin = self.rotary_emb(query_states, seq_len=q_len + cache_len)
            cos, sin = cos.to(query_states.device), sin.to(query_states.device)
            cos = cos[position_ids + cache_len]
            sin = sin[position_ids + cache_len]
            query_states, key_states = apply_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                position_ids + cache_len,
            )

            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

            local_cache_k = list(cache_hidden[0]) if cache_hidden is not None else []
            local_cache_v = list(cache_hidden[1]) if cache_hidden is not None else []
            local_cache_k.append(key_states)
            local_cache_v.append(value_states)

            attn_weights = torch.matmul(query_states, local_cache_k[0].transpose(2, 3)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask

            for i in range(1, len(local_cache_k)):
                attn_weights_i = (query_states * local_cache_k[i]).sum(-1) / math.sqrt(self.head_dim)
                attn_weights = torch.cat((attn_weights, attn_weights_i[..., None]), dim=-1)

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights[..., :q_len], local_cache_v[0])
            for i in range(1, len(local_cache_v)):
                attn_output = attn_output + attn_weights[..., q_len + i - 1][..., None] * local_cache_v[i]

            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
            attn_output = self.o_proj(attn_output)

            if not output_attentions:
                attn_weights = None
            return attn_output, attn_weights, [local_cache_k, local_cache_v]

        past_kv_len = 0
        if past_key_value is not None:
            past_kv_len = past_key_value[0].shape[-2]

        if position_ids is None:
            position_ids = torch.arange(
                past_kv_len,
                past_kv_len + q_len,
                device=hidden_states.device,
                dtype=torch.long,
            ).unsqueeze(0).expand(bsz, -1)
        else:
            position_ids = position_ids.to(device=hidden_states.device, dtype=torch.long)

        rope_seq_len = int(position_ids.max().item()) + 1
        cos, sin = self.rotary_emb(value_states, seq_len=rope_seq_len)
        cos = cos[position_ids]
        sin = sin[position_ids]
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        next_past_key_value = (key_states, value_states) if use_cache else None

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if output_attentions:
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_output = torch.matmul(attn_weights, value_states)
        else:
            attn_weights = None
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights, next_past_key_value


class DraftMLP(nn.Module):
    def __init__(self, config: EAGLE3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class DraftDecoderLayer(nn.Module):
    def __init__(self, config: EAGLE3Config):
        super().__init__()
        self.self_attn = DraftAttention(config=config)
        self.mlp = DraftMLP(config=config)
        self.input_layernorm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hidden_norm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        cache_hidden=None,
        output_attentions=False,
        use_cache=False,
    ):
        normed_emb = self.input_layernorm(input_emb)
        normed_hidden = self.hidden_norm(hidden_states)
        combined = torch.cat((normed_emb, normed_hidden), dim=-1)
        return_hidden = combined
        residual = hidden_states

        attn_out, attn_weights, present_kv = self.self_attn(
            hidden_states=combined,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            cache_hidden=cache_hidden,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states, return_hidden)
        if output_attentions:
            outputs += (attn_weights,)
        if use_cache:
            outputs += (present_kv,)
        return outputs

class EAGLE3DraftModel(nn.Module):
    def __init__(
        self,
        config: EAGLE3Config,
        bias: bool = False,
        total_tokens: int = 59,
        depth: int = 5,
        top_k: int = 10,
        threshold: float = 1.0,
        path: Optional[str] = None,
        load_emb: bool = True,
        tie_word_embeddings: Optional[bool] = None,
    ):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.gradient_checkpointing = False
        if tie_word_embeddings is None:
            tie_word_embeddings = config.tie_word_embeddings
        self.tie_word_embeddings = tie_word_embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.lm_head = nn.Linear(config.hidden_size, config.draft_vocab_size, bias=False)
        self.use_gating = bool(getattr(config, "use_gating", False))
        self.gating_mode = getattr(config, "gating_mode", "residual")
        self.fc = self._build_feature_fusion(config=config, bias=bias)
        self.norm = DraftRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.midlayer = DraftDecoderLayer(config)
        self.logsoftmax = nn.LogSoftmax(dim=-1)
        self.tree_mask_init = None

        d2t = torch.arange(config.draft_vocab_size, dtype=torch.long)
        t2d = torch.full((config.vocab_size,), -1, dtype=torch.long)
        target_vocab_mask = torch.zeros(config.vocab_size, dtype=torch.bool)
        self.register_buffer("d2t", d2t)
        self.register_buffer("t2d", t2d)
        self.register_buffer("target_vocab_mask", target_vocab_mask)

        self.top_k = top_k
        self.total_tokens = total_tokens - 1
        self.depth = depth
        self.threshold = math.log(threshold)
        self.diff_device = False
        self.tree = None
        self.tree_buffer = None
        self.stable_kv = None

        if self.config.draft_vocab_size != self.config.vocab_size:
            self.tie_word_embeddings = False

        if load_emb and path is not None:
            self._load_embed_tokens(path)
            
        for param in self.embed_tokens.parameters():
            param.requires_grad = False
            
        self.init_tree()

    def _build_feature_fusion(self, config: EAGLE3Config, bias: bool):
        if not bool(getattr(config, "use_gating", False)):
            return nn.Linear(config.hidden_size * 3, config.hidden_size, bias=bias)

        gating_mode = getattr(config, "gating_mode", "residual")
        common_kwargs = {
            "hidden_size": config.hidden_size,
            "reduction_factor": int(getattr(config, "gating_reduction_factor", 16)),
            "bias": bias,
            "gate_on_layer": getattr(config, "gating_gate_on_layer", "late"),
        }
        if gating_mode == "context":
            return ContextGatingFusion(**common_kwargs)
        if gating_mode == "delta":
            return DeltaContextGatingFusion(**common_kwargs)
        if gating_mode == "residual":
            return ResidualContextGatingFusion(
                **common_kwargs,
                init_res_scale=float(getattr(config, "gating_init_res_scale", 0.0)),
                init_proj_from_fc_chunks=bool(
                    getattr(config, "gating_init_proj_from_fc_chunks", False)
                ),
            )
        raise ValueError(f"Unsupported gating_mode={gating_mode!r}")

    def _migrate_fc_state_dict_for_gating(self, state_dict):
        if "fc.weight" not in state_dict:
            return state_dict

        migrated = dict(state_dict)
        fc_weight = migrated.pop("fc.weight")
        fc_bias = migrated.pop("fc.bias", None)

        if isinstance(self.fc, ResidualContextGatingFusion):
            migrated["fc.fc_old.weight"] = fc_weight
            if fc_bias is not None:
                migrated["fc.fc_old.bias"] = fc_bias
            return migrated

        hidden_size = fc_weight.shape[0]
        migrated["fc.proj_early.weight"] = fc_weight[:, :hidden_size]
        migrated["fc.proj_mid.weight"] = fc_weight[:, hidden_size: 2 * hidden_size]
        migrated["fc.proj_late.weight"] = fc_weight[:, 2 * hidden_size:]
        if fc_bias is not None and getattr(self.fc.proj_early, "bias", None) is not None:
            shared_bias = fc_bias / 3.0
            migrated["fc.proj_early.bias"] = shared_bias
            migrated["fc.proj_mid.bias"] = shared_bias
            migrated["fc.proj_late.bias"] = shared_bias
        return migrated

    @staticmethod
    def _migrate_fc_state_dict_for_plain(state_dict):
        migrated = dict(state_dict)
        if "fc.fc_old.weight" in migrated:
            migrated["fc.weight"] = migrated.pop("fc.fc_old.weight")
            fc_old_bias = migrated.pop("fc.fc_old.bias", None)
            if fc_old_bias is not None:
                migrated["fc.bias"] = fc_old_bias
        elif all(
            key in migrated
            for key in ("fc.proj_early.weight", "fc.proj_mid.weight", "fc.proj_late.weight")
        ):
            migrated["fc.weight"] = torch.cat(
                (
                    migrated.pop("fc.proj_early.weight"),
                    migrated.pop("fc.proj_mid.weight"),
                    migrated.pop("fc.proj_late.weight"),
                ),
                dim=1,
            )
            bias_keys = ("fc.proj_early.bias", "fc.proj_mid.bias", "fc.proj_late.bias")
            if all(key in migrated for key in bias_keys):
                bias = migrated.pop("fc.proj_early.bias")
                bias = bias + migrated.pop("fc.proj_mid.bias")
                bias = bias + migrated.pop("fc.proj_late.bias")
                migrated["fc.bias"] = bias

        for key in list(migrated.keys()):
            if (
                key.startswith("fc.proj_")
                or key.startswith("fc.gate.")
                or key.startswith("fc.gate_norm.")
                or key.startswith("fc.anchor_norm.")
                or key.startswith("fc.delta_")
                or key == "fc.res_scale"
            ):
                migrated.pop(key, None)
        return migrated

    def load_state_dict(self, state_dict, strict: bool = True):
        if self.use_gating:
            state_dict = self._migrate_fc_state_dict_for_gating(state_dict)
        else:
            state_dict = self._migrate_fc_state_dict_for_plain(state_dict)
        return super().load_state_dict(state_dict, strict=strict)

    def _load_tensor_from_weights(self, path: str, tensor_name: str) -> Optional[torch.Tensor]:
        from safetensors import safe_open

        def _read_tensor_from_file(file_path: str, name: str) -> Optional[torch.Tensor]:
            if not os.path.exists(file_path):
                return None
            with safe_open(file_path, framework="pt", device="cpu") as f:
                if name in f.keys():
                    return f.get_tensor(name)
            return None

        try:
            index_path = os.path.join(path, "model.safetensors.index.json")
            if os.path.exists(index_path):
                with open(index_path, "r", encoding="utf-8") as f:
                    index_json = json.load(f)
                shard_file = index_json.get("weight_map", {}).get(tensor_name)
                if shard_file is not None:
                    tensor = _read_tensor_from_file(os.path.join(path, shard_file), tensor_name)
                    if tensor is not None:
                        return tensor

            single_path = os.path.join(path, "model.safetensors")
            tensor = _read_tensor_from_file(single_path, tensor_name)
            if tensor is not None:
                return tensor
        except Exception:
            pass

        # 2) HF Hub repo id fallback
        try:
            from huggingface_hub import hf_hub_download

            try:
                index_local = hf_hub_download(repo_id=path, filename="model.safetensors.index.json")
                with open(index_local, "r", encoding="utf-8") as f:
                    index_json = json.load(f)
                shard_file = index_json.get("weight_map", {}).get(tensor_name)
                if shard_file is not None:
                    shard_local = hf_hub_download(repo_id=path, filename=shard_file)
                    tensor = _read_tensor_from_file(shard_local, tensor_name)
                    if tensor is not None:
                        return tensor
            except Exception:
                pass

            try:
                single_local = hf_hub_download(repo_id=path, filename="model.safetensors")
                tensor = _read_tensor_from_file(single_local, tensor_name)
                if tensor is not None:
                    return tensor
            except Exception:
                pass
        except Exception:
            pass

        return None

    def _load_embed_tokens(self, path: str):
        try:
            tensor = self._load_tensor_from_weights(path, "model.embed_tokens.weight")
            if tensor is not None:
                self.embed_tokens.weight.data.copy_(tensor.to(self.embed_tokens.weight.dtype))
            else:
                print(f"[warn] Could not find model.embed_tokens.weight in {path}")
        except Exception as e:
            print(f"Failed to load embed_tokens from {path}, error: {e}")
        
        # Tie lm_head với embed_tokens
        if self.tie_word_embeddings and self.config.draft_vocab_size == self.config.vocab_size:
            self.lm_head.weight = self.embed_tokens.weight
            print(f"[info] Tied lm_head.weight with embed_tokens.weight")
    
    def set_draft_vocab(self, kept_token_ids: torch.Tensor):
        kept_token_ids = kept_token_ids.to(dtype=torch.long, device=self.d2t.device)
        if kept_token_ids.numel() != self.config.draft_vocab_size:
            raise ValueError(
                f"Expected {self.config.draft_vocab_size} kept tokens, got {kept_token_ids.numel()}"
            )

        self.d2t.copy_(kept_token_ids)
        self.t2d.fill_(-1)
        self.t2d[kept_token_ids] = torch.arange(kept_token_ids.numel(), device=self.t2d.device, dtype=torch.long)
        self.target_vocab_mask.zero_()
        self.target_vocab_mask[kept_token_ids] = True
    
    def init_tree(self):
        dev = self.embed_tokens.weight.device
        self.tree_mask_init = torch.eye(self.top_k, device=dev)[None, None]
        self.position_ids = torch.zeros(self.top_k, device=dev, dtype=torch.long)
        
    def reset(self):
        self.tree_mask = None
        
    def reset_kv(self):
        self.stable_kv = None
        
    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        bsz, tgt_len = input_shape
        combined_len = tgt_len + past_key_values_length

        min_dtype = torch.finfo(inputs_embeds.dtype).min
        mask = torch.full((tgt_len, combined_len), min_dtype, device=inputs_embeds.device)

        query_positions = torch.arange(
            past_key_values_length,
            past_key_values_length + tgt_len,
            device=inputs_embeds.device,
        ).view(tgt_len, 1)
        key_positions = torch.arange(combined_len, device=inputs_embeds.device).view(1, combined_len)
        causal = key_positions <= query_positions
        mask.masked_fill_(causal, 0)
        mask = mask.to(inputs_embeds.dtype)

        if attention_mask is not None:
            expanded = attention_mask[:, None, None, :].expand(bsz, 1, tgt_len, combined_len)
            expanded = expanded.to(inputs_embeds.dtype)
            expanded = (1.0 - expanded) * min_dtype
            mask = mask[None, None, :, :] + expanded
        else:
            mask = mask[None, None, :, :].expand(bsz, 1, tgt_len, combined_len)
        return mask
    
    def _prepare_tree_attention_mask(self, tree_attn_mask, inputs_embeds, past_key_values_length) -> torch.Tensor:
        n = tree_attn_mask.shape[0]
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        min_val = torch.finfo(dtype).min
 
        # Full mask: (1, 1, n, past_len + n)
        total_len = past_key_values_length + n
        mask = torch.full((1, 1, n, total_len), min_val, device=device, dtype=dtype)
 
        # Past prefix: all draft tokens can attend freely to the cached prefix
        mask[:, :, :, :past_key_values_length] = 0.0
 
        # Tree part: apply the boolean tree mask
        # tree_attn_mask[i, j] = True  →  token i CAN attend to token j  →  mask = 0
        # tree_attn_mask[i, j] = False →  blocked  →  mask = min_val (already set)
        tree_mask_float = torch.where(
            tree_attn_mask,
            torch.zeros(n, n, device=device, dtype=dtype),
            torch.full((n, n), min_val, device=device, dtype=dtype),
        )
        mask[:, :, :, past_key_values_length:] = tree_mask_float.unsqueeze(0).unsqueeze(0)
 
        return mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_hidden=None,
        use_cache=True,
        output_attentions=False,
        std: Optional[float] = None,
        return_hidden: bool = False,
        return_pre_norm_hidden: bool = False,
    ):
        batch_size, seq_length, _ = hidden_states.shape
        past_key_values_length = 0

        with torch.no_grad():
            inputs_embeds = self.embed_tokens(input_ids)

        if past_key_values is not None and len(past_key_values) > 0:
            past_kv = past_key_values[0]
            if past_kv is not None:
                past_key_values_length = past_kv[0].shape[2]

        seq_length_with_past = seq_length + past_key_values_length

        if position_ids is None:
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=hidden_states.device,
            ).unsqueeze(0)

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length_with_past), dtype=torch.bool, device=hidden_states.device)

        if attention_mask.dim() == 4:
            attn_mask = attention_mask
        else:
            attn_mask = self._prepare_decoder_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
            )

        inputs_embeds = inputs_embeds.to(hidden_states.dtype)
        if hidden_states.shape[-1] != inputs_embeds.shape[-1]:
            hidden_states = self.fc(hidden_states)
        past_kv = past_key_values[0] if past_key_values is not None else None

        layer_outputs = self.midlayer(
            input_emb=inputs_embeds,
            hidden_states=hidden_states,
            attention_mask=attn_mask,
            position_ids=position_ids,
            past_key_value=past_kv,
            cache_hidden=cache_hidden,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )

        hidden_states_out = layer_outputs[0]
        hidden_states_raw = hidden_states_out
        if use_cache:
            present_kv = layer_outputs[3 if output_attentions else 2]
            next_cache = present_kv if cache_hidden is not None else [present_kv]
        else:
            next_cache = None

        hidden_states_out = self.norm(hidden_states_out)
        logits = self.lm_head(hidden_states_out)
        if return_hidden:
            hidden_to_return = hidden_states_raw if return_pre_norm_hidden else hidden_states_out
            return logits, next_cache, hidden_to_return
        return logits, next_cache

    @torch.no_grad()
    def topK_genrate(
        self,
        hidden_states: torch.Tensor,   # [1, 1, H*3]  eagle3 hidden of last accepted token
        input_ids:     torch.Tensor,   # [1, L]  full output ids so far (including accepted token)
        head:          nn.Module,      # base model lm_head (passed for API compatibility; not used)
        logits_processor,
    ):
        """
        Build a dynamic speculation tree for the next ``total_tokens`` draft
        tokens and return the four tensors needed by ``tree_decoding`` /
        ``evaluate_posterior`` / ``update_inference_inputs``.
 
        This is a faithful port of ``Model.topK_genrate`` from cnets.py.
 
        Parameters
        ----------
        hidden_states   : [1, 1, H*3]  — EAGLE-3 fused hidden state of the
                          last accepted token (early+mid+late features).
        input_ids       : [1, L]        — full sequence so far; the last token
                          is the one we are expanding from.
        head            : base-model lm_head (kept for API compatibility).
        logits_processor: HuggingFace LogitsProcessorList or None.
 
        Returns
        -------
        draft_tokens       : [1, total_tokens+1]  long  (includes sample_token at pos 0)
        retrieve_indices   : [num_leaves, max_depth]  long
        tree_mask          : [1, 1, total_tokens+1, total_tokens+1]  float
        tree_position_ids  : [total_tokens+1]  long
        """
        input_ids = input_ids.to(hidden_states.device)
 
        total_tokens = self.total_tokens
        depth        = self.depth
        top_k        = self.top_k
 
        # The token we are drafting *from* (already accepted by base model)
        sample_token = input_ids[:, -1]
 
        scores_list  = []   # cumulative log-probs  per generation step
        parents_list = []   # parent indices        per generation step
        ss_token     = []   # draft-vocab token ids per generation step
 
        # Remove the very first padding token (BOS-like prefix) from input_ids
        # before feeding to the draft model — same slice as original.
        input_ids = input_ids[:, 1:]
        input_ids = input_ids.to(hidden_states.device)
 
        len_posi = input_ids.shape[1]   # absolute position of last accepted token
        self.reset()

        # `tree_mask_init` / `position_ids` are plain attributes (not buffers),
        # so they are not moved automatically by `.to(device)`. Ensure they are
        # on the same device as current tensors.
        if (
            self.tree_mask_init is None
            or self.tree_mask_init.device != hidden_states.device
            or self.position_ids.device != hidden_states.device
        ):
            self.tree_mask_init = torch.eye(self.top_k, device=hidden_states.device)[None, None]
            self.position_ids = torch.zeros(self.top_k, device=hidden_states.device, dtype=torch.long)
 
        # ── Prefill / KV-cache reuse ──────────────────────────────────────
        # If we have a stable KV cache from the previous step, only re-run
        # the draft model on tokens not yet cached.
        #
        # Note:
        # Newer engine flow passes only the latest fused hidden state
        # (shape [B, 1, H*3]) while `input_ids` may contain the whole prefix.
        # We therefore align prefill lengths to avoid cat-size mismatch in
        # DraftDecoderLayer (input_emb vs hidden_states).
        prefill_input_ids = input_ids
        prefill_hidden_states = hidden_states
        prefill_position_ids = None

        if hasattr(self, "stable_kv") and self.stable_kv is not None:
            kv_len = self.stable_kv[0][0].shape[2]
            prefill_input_ids = input_ids[:, kv_len:]

            # Nothing new to prefill: keep previous cache and derive last hidden
            # from the provided fused hidden state.
            if prefill_input_ids.shape[1] == 0:
                past_key_values = self.stable_kv
                out_hidden = self.fc(prefill_hidden_states) \
                    if prefill_hidden_states.shape[-1] != self.hidden_size else prefill_hidden_states
            else:
                # Align hidden-state length with uncached token length.
                if prefill_hidden_states.shape[1] != prefill_input_ids.shape[1]:
                    if prefill_hidden_states.shape[1] == 1:
                        # Common case for the updated engine: use only last uncached token.
                        prefill_input_ids = prefill_input_ids[:, -1:]
                        prefill_position_ids = torch.full(
                            (prefill_input_ids.shape[0], 1),
                            kv_len + prefill_input_ids.shape[1] - 1,
                            dtype=torch.long,
                            device=prefill_input_ids.device,
                        )
                    else:
                        use_len = min(prefill_hidden_states.shape[1], prefill_input_ids.shape[1])
                        prefill_hidden_states = prefill_hidden_states[:, -use_len:, :]
                        prefill_input_ids = prefill_input_ids[:, -use_len:]

                _, past_key_values, out_hidden = self(
                    prefill_hidden_states,
                    input_ids=prefill_input_ids,
                    past_key_values=self.stable_kv,
                    position_ids=prefill_position_ids,
                    use_cache=True,
                    return_hidden=True,
                )
        else:
            # First call: if only one hidden state is available, prefill only the
            # last token to keep sequence lengths consistent.
            if prefill_hidden_states.shape[1] != prefill_input_ids.shape[1]:
                if prefill_hidden_states.shape[1] == 1:
                    prefill_input_ids = prefill_input_ids[:, -1:]
                    prefill_position_ids = torch.full(
                        (prefill_input_ids.shape[0], 1),
                        len_posi - 1,
                        dtype=torch.long,
                        device=prefill_input_ids.device,
                    )
                else:
                    use_len = min(prefill_hidden_states.shape[1], prefill_input_ids.shape[1])
                    prefill_hidden_states = prefill_hidden_states[:, -use_len:, :]
                    prefill_input_ids = prefill_input_ids[:, -use_len:]

            _, past_key_values, out_hidden = self(
                prefill_hidden_states,
                input_ids=prefill_input_ids,
                position_ids=prefill_position_ids,
                use_cache=True,
                return_hidden=True,
            )
        self.stable_kv = past_key_values
 
        # Hidden state of the last token (from which we expand)
        last_hidden = out_hidden[:, -1]   # [1, H]
 
        # Log-softmax over draft vocab
        last_headout = self.lm_head(self.norm(last_hidden))   # [1, draft_vocab]
        last_p       = self.logsoftmax(last_headout)
 
        # Top-k tokens for the first draft layer
        top      = torch.topk(last_p, top_k, dim=-1)
        topk_index, topk_p = top.indices, top.values   # [1, top_k]
 
        scores = topk_p[0]                             # [top_k]
        scores_list.append(scores[None])               # [(1, top_k)]
        parents_list.append(torch.zeros(1, dtype=torch.long, device=scores.device))
 
        # Map draft-vocab → target-vocab when the two vocabs differ
        if self.config.vocab_size == self.config.draft_vocab_size:
            ss_token.append(topk_index)       # [1, top_k]
            input_ids = topk_index
        else:
            mapped_tokens = self.d2t[topk_index]
            ss_token.append(mapped_tokens)
            input_ids = mapped_tokens
 
        # Repeat the hidden state once per top-k candidate
        input_hidden = last_hidden[None].repeat(1, top_k, 1)   # [1, top_k, H]
 
        # Initialise the tree attention mask for this step's top-k candidates.
        # tree_mask_init is (1, 1, top_k, top_k) identity — each sibling
        # attends only to itself.
        tree_mask = self.tree_mask_init

        topk_cs_index = torch.arange(top_k, device=self.embed_tokens.weight.device)
 
        # Depth loop (mirrors original cnets.py exactly)
        for i in range(depth):
            self.tree_mask = tree_mask
 
            # Absolute position IDs for this depth level
            position_ids = len_posi + self.position_ids   # [top_k]
 
            _, past_key_values, out_hidden = self(
                input_hidden, input_ids=input_ids,
                past_key_values=past_key_values,
                position_ids=position_ids, use_cache=True,
                return_hidden=True,
            )
            len_posi += 1
 
            # Parent index bias — encodes which node at the previous depth
            # is the parent of each node at this depth.
            # Mirrors the original:  bias = 1 + top_k^2*(i-1) + top_k*(i>0)
            bias1 = top_k if i > 0 else 0
            bias2 = max(0, i - 1)
            bias  = 1 + top_k ** 2 * bias2 + bias1
            parents = topk_cs_index + bias
            parents_list.append(parents)
 
            # Log-probs for this depth level
            last_headout = self.lm_head(self.norm(out_hidden[0]))   # [top_k, draft_vocab]
            last_p       = self.logsoftmax(last_headout)
 
            top = torch.topk(last_p, top_k, dim=-1)
            topk_index, topk_p = top.indices, top.values   # [top_k, top_k]
 
            # Cumulative scores: each child gets parent_score + child_score
            cu_scores = topk_p + scores[:, None]           # [top_k, top_k]
 
            # Globally select the best top_k nodes across all branches
            topk_cs       = torch.topk(cu_scores.view(-1), top_k, dim=-1)
            topk_cs_index = topk_cs.indices   # [top_k]  — flat indices in [top_k * top_k]
            topk_cs_p     = topk_cs.values    # [top_k]
            scores        = topk_cs_p
 
            # Which parent nodes were selected?
            out_ids = topk_cs_index // top_k   # [top_k]
            input_hidden = out_hidden[:, out_ids]   # [1, top_k, H]
 
            # Draft-vocab ids of selected children
            input_ids = topk_index.view(-1)[topk_cs_index][None]   # [1, top_k]
 
            if self.config.vocab_size == self.config.draft_vocab_size:
                ss_token.append(topk_index)
            else:
                mapped_input_ids = self.d2t[input_ids]
                input_ids = mapped_input_ids
                ss_token.append(self.d2t[topk_index])
 
            scores_list.append(cu_scores)
 
            # Extend the tree mask: carry forward the parent's mask columns
            # and append a fresh identity block for the new level.
            tree_mask = torch.cat(
                (tree_mask[:, :, out_ids], self.tree_mask_init), dim=3
            )
 
        # Select top total_tokens nodes from the full candidate pool 
        scores_list   = torch.cat(scores_list, dim=0).view(-1)     # [total_candidates]
        ss_token_list = torch.cat(ss_token,    dim=0).view(-1)     # [total_candidates]
 
        top_scores       = torch.topk(scores_list, total_tokens, dim=-1)
        top_scores_index = top_scores.indices
        top_scores_index = torch.sort(top_scores_index).values     # keep ascending order
 
        draft_tokens  = ss_token_list[top_scores_index]
        draft_tokens  = torch.cat((sample_token, draft_tokens), dim=0)   # prepend accepted token
 
        # Build tree_mask and tree_position_ids 
        # Recover parent pointers for each selected node.
        draft_parents = torch.cat(parents_list, dim=0)[top_scores_index // top_k].long()
 
        # Map each parent's flat index back into the selected set.
        mask_index = torch.searchsorted(top_scores_index, draft_parents - 1, right=False)
        mask_index[draft_parents == 0] = -1
        mask_index = mask_index + 1
        mask_index_list = mask_index.tolist()
 
        # Boolean causal mask: token i can attend to token j iff j is on
        # the path from root to i.
        tree_mask = torch.eye(total_tokens + 1, dtype=torch.bool)
        tree_mask[:, 0] = True
        for i in range(total_tokens):
            tree_mask[i + 1].add_(tree_mask[mask_index_list[i]])
 
        # Position of each token = depth in the tree (number of ancestors).
        tree_position_ids = torch.sum(tree_mask, dim=1) - 1
 
        # Convert to float additive mask expected by base-model attention.
        tree_mask = tree_mask.float()[None, None]   # [1, 1, T+1, T+1]
        draft_tokens = draft_tokens[None]           # [1, T+1]
 
        del parents_list, scores_list, ss_token, ss_token_list, draft_parents
 
        # Build retrieve_indices
        # For each *leaf* node, record the full root-to-leaf path of token
        # indices (0 = accepted token, 1..T = draft positions).
        max_depth    = torch.max(tree_position_ids) + 1
        noleaf_index = torch.unique(mask_index).tolist()
        noleaf_num   = len(noleaf_index) - 1
        leaf_num     = total_tokens - noleaf_num
 
        retrieve_indices = (torch.zeros(leaf_num, max_depth.item(), dtype=torch.long) - 1).tolist()
 
        rid              = 0
        position_ids_list = tree_position_ids.tolist()
 
        for i in range(total_tokens + 1):
            if i not in noleaf_index:
                cid   = i
                depth = position_ids_list[i]
                for j in reversed(range(depth + 1)):
                    retrieve_indices[rid][j] = cid
                    cid = mask_index_list[cid - 1]
                rid += 1
 
        # When sampling, sort retrieve_indices so shorter (more certain)
        # paths come first — matches original behaviour.
        if logits_processor is not None:
            maxitem = total_tokens + 5
 
            def custom_sort(lst):
                return [x if x >= 0 else maxitem for x in lst]
 
            retrieve_indices = sorted(retrieve_indices, key=custom_sort)
 
        retrieve_indices = torch.tensor(retrieve_indices, dtype=torch.long)
 
        del mask_index, mask_index_list, noleaf_index, noleaf_num, leaf_num, max_depth, rid
 
        tree_position_ids = tree_position_ids.to(hidden_states.device)
 
        return draft_tokens, retrieve_indices, tree_mask, tree_position_ids
    
    @torch.no_grad()
    def generate_candidates(self, hidden_states, input_ids, past_key_values=None,
                            temperature=0.0, top_p=0.0, top_k_tokens=0):
        logits, next_cache = self.forward(
            hidden_states=hidden_states,
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        if temperature > 1e-5:
            logits = logits / temperature
            if top_p > 0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_indices_to_remove] = float("-inf")
                logits = sorted_logits.scatter(-1, sorted_indices, sorted_logits)
            probs      = F.softmax(logits[:, -1, :], dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
 
        if hasattr(self, "d2t") and self.d2t is not None:
            next_token = self.d2t[next_token]
 
        return next_token, next_cache
