import json
import os
import random
from typing import List, Optional
from dataclasses import dataclass
 
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper, TopKLogitsWarper
 
try:
    from .qwen_base import KVQwen25ForCausalLM
    from .qwen_config import EAGLE3Config, QWEN25_CODER_CONFIGS, get_eagle3_spec
    from .qwen_draft import EAGLE3DraftModel
    from .qwen_kv_cache import QwenKVCache
except ImportError:
    from qwen_base import KVQwen25ForCausalLM
    from qwen_config import EAGLE3Config, QWEN25_CODER_CONFIGS, get_eagle3_spec
    from qwen_draft import EAGLE3DraftModel
    from qwen_kv_cache import QwenKVCache


def prepare_logits_processor(temperature: float = 0.0, top_p: float = 0.0, top_k: int = 0):

    processors = LogitsProcessorList()
    if temperature > 1e-5 and temperature != 1.0:
        processors.append(TemperatureLogitsWarper(temperature))
    if top_p > 0 and top_p < 1.0:
        processors.append(TopPLogitsWarper(top_p))
    if top_k > 0:
        processors.append(TopKLogitsWarper(top_k))
    if len(processors) > 0:
        return processors
    if temperature > 1e-5:
        return processors
    return None

def _evaluate_posterior(
    logits: torch.Tensor,      # [num_paths, max_depth, vocab_size]
    candidates: torch.Tensor,  # [num_paths, max_depth]  long  (padded with -1)
    logits_processor,
):
    """
    Faithful port of ``evaluate_posterior`` from eagle/model/utils.py.
 
    Chooses the best draft candidate and returns the acceptance length and
    the sampling distribution for the bonus token.
 
    Parameters
    ----------
    logits          : [num_paths, max_depth, V]  — base-model logits gathered
                      at retrieve_indices positions.
    candidates      : [num_paths, max_depth]     — token ids for each path
                      (position 0 = already-accepted root token; may be padded
                      with -1).
    logits_processor: HuggingFace LogitsProcessorList or None.
 
    Returns
    -------
    best_candidate  : int   — index into the first dimension of candidates.
    accept_length   : int   — number of draft tokens accepted (0-based; 0
                              means only the bonus token is used).
    sample_p        : Tensor [vocab_size]  — distribution for bonus token.
    """
    if logits_processor is None:
        # Greedy: accept the longest prefix where base argmax == draft token.
        posterior_mask = (
            candidates[:, 1:].to(logits.device) == logits[:, :-1].argmax(dim=-1)
        ).int()
        # cumprod makes accept_length the length of the longest all-matching prefix
        candidates_accept_length = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
        accept_length = candidates_accept_length.max()
        if accept_length == 0:
            best_candidate = torch.tensor(0, dtype=torch.long, device=candidates.device)
        else:
            best_candidate = torch.argmax(candidates_accept_length).to(torch.long)
        sample_p = torch.softmax(logits[best_candidate, accept_length], dim=-1)
        return best_candidate, accept_length.item(), sample_p
 
    else:
        # Stochastic acceptance (mirrors the original token-by-token loop).
        accept_length = 1
        accept_cand   = candidates[0][:1]
        best_candidate = 0
        for i in range(1, candidates.shape[1]):
            if i != accept_length:
                break
            adjustflag = False
            is_eq = (candidates[:, :accept_length] == accept_cand).all(dim=1)
            fi    = torch.nonzero(is_eq, as_tuple=True)[0][0]
            gt_logits = logits[fi, i - 1][None]
            gt_logits = logits_processor(None, gt_logits)[0]
            gtp       = torch.softmax(gt_logits, dim=0)
            candidates_set: List[int] = []
            for j in range(candidates.shape[0]):
                if is_eq[j]:
                    x  = candidates[j, i]
                    xi = x.item()
                    if xi in candidates_set or xi == -1:
                        continue
                    candidates_set.append(xi)
                    r  = random.random()
                    px = gtp[xi]
                    if r <= px:
                        accept_cand    = torch.cat((accept_cand, x[None]), dim=0)
                        accept_length += 1
                        best_candidate = j
                        break
                    else:
                        gtp[xi] = 0
                        gtp     = gtp / gtp.sum()
                        adjustflag = True
        if adjustflag and accept_length != candidates.shape[1]:
            sample_p = gtp
        else:
            gt_logits = logits[best_candidate, accept_length - 1][None]
            gt_logits = logits_processor(None, gt_logits)[0]
            sample_p  = torch.softmax(gt_logits, dim=0)
        return torch.tensor(best_candidate), accept_length - 1, sample_p


class Qwen25CoderEAGLE3(nn.Module):
    def __init__(
        self,
        base_model: KVQwen25ForCausalLM,
        base_model_path: str,
        ea_model_path: str,
        total_token: int = 60,
        depth: int = 5,
        top_k: int = 10,
        threshold: float = 1.0,
        ea_layer_state_dict: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        self.base_model_path = base_model_path
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=False)

        config_path = os.path.join(ea_model_path, "config.json")
        if not os.path.exists(config_path):
            parent_config_path = os.path.join(os.path.dirname(ea_model_path), "config.json")
            if os.path.exists(parent_config_path):
                config_path = parent_config_path

        if os.path.exists(config_path):
            eagle3_config = EAGLE3Config.load(config_path)
        else:
            eagle3_config = EAGLE3Config.from_model_config(self.config)

        config_override_keys = (
            "use_gating",
            "gating_mode",
            "gating_reduction_factor",
            "gating_gate_on_layer",
            "gating_init_res_scale",
            "gating_init_proj_from_fc_chunks",
        )
        for key in config_override_keys:
            if key in kwargs and kwargs[key] is not None:
                setattr(eagle3_config, key, kwargs[key])

        # Only inherit tie_word_embeddings from the base model when draft vocab
        # matches target vocab. For reduced draft vocab, tying is invalid.
        base_tie_word_embeddings = getattr(self.config, "tie_word_embeddings", None)
        if (
            base_tie_word_embeddings is not None
            and eagle3_config.draft_vocab_size == eagle3_config.vocab_size
        ):
            if eagle3_config.tie_word_embeddings != base_tie_word_embeddings:
                print(
                    "[info] Overriding draft config tie_word_embeddings "
                    f"({eagle3_config.tie_word_embeddings}) -> ({base_tie_word_embeddings}) "
                    "to match base model config."
                )
            eagle3_config.tie_word_embeddings = base_tie_word_embeddings
 
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                con = json.load(f)
            bias = con.get("bias", False)
        except Exception:
            bias = False

        self.ea_layer = EAGLE3DraftModel(
            config=eagle3_config,
            bias=bias,
            total_tokens=total_token,
            depth=depth,
            top_k=top_k,
            threshold=threshold,
            path=base_model_path,
            load_emb=True,
        )

        vocab_map_path = os.path.join(ea_model_path, "draft_vocab.pt")
        if os.path.isfile(vocab_map_path):
            vocab_map = torch.load(vocab_map_path, map_location="cpu")
            kept_token_ids = vocab_map.get("d2t")
            if kept_token_ids is not None:
                self.ea_layer.set_draft_vocab(kept_token_ids=kept_token_ids)
                print(
                    f"[EAGLE-3] Loaded draft vocab mapping from: {vocab_map_path} "
                    f"(size={int(kept_token_ids.numel())})"
                )

        device = base_model.base_model.model.layers[-1].self_attn.q_proj.weight.device
        self.ea_layer.diff_device = False

        if eagle3_config.vocab_size == eagle3_config.draft_vocab_size:
            if hasattr(self.ea_layer, "d2t"):
                del self.ea_layer.d2t
            if hasattr(self.ea_layer, "t2d"):
                del self.ea_layer.t2d

        if ea_layer_state_dict is not None:
            self.ea_layer.load_state_dict(ea_layer_state_dict, strict=False)

        self.ea_layer.to(base_model.dtype).to(device)

        self._base_total_tokens = int(self.ea_layer.total_tokens)
        self._base_top_k = int(self.ea_layer.top_k)
        self._base_depth = int(self.ea_layer.depth)
        self._current_decode_budget = (
            self._base_total_tokens,
            self._base_top_k,
            self._base_depth,
        )
        self._cold_start_tree_iterations = 3
        self._cold_start_total_tokens = min(self._base_total_tokens, 8)
        self._cold_start_top_k = min(self._base_top_k, 4)
        self._cold_start_depth = min(self._base_depth, 2)

    def _set_decode_budget(self, total_tokens: int, top_k: int, depth: int):
        next_budget = (
            max(1, int(total_tokens)),
            max(1, int(top_k)),
            max(1, int(depth)),
        )
        if next_budget == self._current_decode_budget:
            return False
        self.ea_layer.total_tokens, self.ea_layer.top_k, self.ea_layer.depth = next_budget
        self.ea_layer.init_tree()
        self._current_decode_budget = next_budget
        return True

    def _reset_decode_budget(self):
        self._set_decode_budget(
            total_tokens=self._base_total_tokens,
            top_k=self._base_top_k,
            depth=self._base_depth,
        )

    def _select_cold_start_tree_budget(self, remaining_tokens: int):
        total_tokens = max(1, min(self._cold_start_total_tokens, remaining_tokens))
        return total_tokens, self._cold_start_top_k, self._cold_start_depth
    
    def _select_tree_budget(
        self,
        acceptance_rate: float,
        consecutive_zero_accepts: int,
        remaining_tokens: int,
    ):
        total_tokens = self._base_total_tokens
        top_k = self._base_top_k
        depth = self._base_depth

        if consecutive_zero_accepts >= 2 or acceptance_rate < 0.10:
            total_tokens = min(total_tokens, 6)
            top_k = min(top_k, 4)
            depth = min(depth, 2)
        elif acceptance_rate < 0.18:
            total_tokens = min(total_tokens, 8)
            top_k = min(top_k, 4)
            depth = min(depth, 2)
        elif acceptance_rate < 0.28:
            total_tokens = min(total_tokens, 14)
            top_k = min(top_k, 5)
            depth = min(depth, 3)
        elif acceptance_rate < 0.40:
            total_tokens = min(total_tokens, 16)
            top_k = min(top_k, 6)
            depth = min(depth, 3)

        total_tokens = max(1, min(total_tokens, remaining_tokens))
        return total_tokens, top_k, depth

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        eagle3_model_path: str,
        total_token: int = 60,
        depth: int = 5,
        top_k: int = 10,
        threshold: float = 1.0,
        **kwargs,
    ) -> "Qwen25CoderEAGLE3":
        if "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = torch.bfloat16

        draft_config_overrides = {}
        for key in (
            "use_gating",
            "gating_mode",
            "gating_reduction_factor",
            "gating_gate_on_layer",
            "gating_init_res_scale",
            "gating_init_proj_from_fc_chunks",
        ):
            if key in kwargs:
                draft_config_overrides[key] = kwargs.pop(key)

        print(f"[EAGLE-3] Loading TARGET model from: {base_model_path}")
        base_model = KVQwen25ForCausalLM.from_pretrained(base_model_path, **kwargs)
        print(f"[EAGLE-3] TARGET model loaded successfully (dtype={base_model.dtype})")
        ea_layer_state_dict = None

        safetensors_path = os.path.join(eagle3_model_path, "model.safetensors")
        pytorch_path = os.path.join(eagle3_model_path, "pytorch_model.bin")

        print(f"[EAGLE-3] Loading DRAFT model from: {eagle3_model_path}")
        if os.path.exists(safetensors_path):
            from safetensors.torch import load_file

            ea_layer_state_dict = load_file(safetensors_path)
            print(f"[EAGLE-3] DRAFT model weights loaded from: {safetensors_path}")
        elif os.path.exists(pytorch_path):
            ea_layer_state_dict = torch.load(pytorch_path, map_location="cpu")
            print(f"[EAGLE-3] DRAFT model weights loaded from: {pytorch_path}")
        else:
            try:
                from huggingface_hub import hf_hub_download

                try:
                    model_file = hf_hub_download(eagle3_model_path, "model.safetensors")
                    from safetensors.torch import load_file

                    ea_layer_state_dict = load_file(model_file)
                    print(f"[EAGLE-3] DRAFT model weights downloaded and loaded")
                except Exception:
                    model_file = hf_hub_download(eagle3_model_path, "pytorch_model.bin")
                    ea_layer_state_dict = torch.load(model_file, map_location="cpu")
                    print(f"[EAGLE-3] DRAFT model weights downloaded and loaded")
            except Exception as e:
                print(f"[EAGLE-3] Error occurred while downloading DRAFT model: {e}")

        model = cls(
            base_model=base_model,
            base_model_path=base_model_path,
            ea_model_path=eagle3_model_path,
            total_token=total_token,
            depth=depth,
            top_k=top_k,
            threshold=threshold,
            ea_layer_state_dict=ea_layer_state_dict,
            **draft_config_overrides,
        )
        model.ea_layer.total_tokens = total_token - 1
        print(f"[EAGLE-3] EAGLE-3 model fully initialized (target + draft)")
        return model

    def get_tokenizer(self):
        return self.tokenizer

    @staticmethod
    def _get_cache_seq_len(past_key_values) -> int:
        if past_key_values is None:
            return 0
        if hasattr(past_key_values, "get_seq_length"):
            try:
                return int(past_key_values.get_seq_length())
            except Exception:
                pass
        if isinstance(past_key_values, (list, tuple)) and len(past_key_values) > 0:
            layer0 = past_key_values[0]
            if isinstance(layer0, (list, tuple)) and len(layer0) > 0 and torch.is_tensor(layer0[0]):
                return int(layer0[0].shape[-2])
        return 0

    @staticmethod
    def _crop_past_key_values(past_key_values, new_seq_len: int):
        if past_key_values is None:
            return None
        if isinstance(past_key_values, QwenKVCache):
            past_key_values.crop(new_seq_len)
            return past_key_values
        if hasattr(past_key_values, "crop"):
            try:
                past_key_values.crop(new_seq_len)
                return past_key_values
            except Exception:
                pass
        if isinstance(past_key_values, (list, tuple)):
            cropped = []
            for layer in past_key_values:
                if (isinstance(layer, (list, tuple)) and len(layer) >= 2
                        and torch.is_tensor(layer[0]) and torch.is_tensor(layer[1])):
                    k = layer[0][..., :new_seq_len, :].contiguous()
                    v = layer[1][..., :new_seq_len, :].contiguous()
                    cropped.append((k, v, *layer[2:]) if isinstance(layer, tuple) else [k, v, *layer[2:]])
                else:
                    cropped.append(layer)
            return tuple(cropped) if isinstance(past_key_values, tuple) else cropped
        return past_key_values

    @staticmethod
    def _select_past_key_values(
        past_key_values_old,
        past_key_values_new,
        select_indices: torch.Tensor,
        prev_length: Optional[int] = None,
    ):
        if past_key_values_new is None:
            return past_key_values_old

        if isinstance(past_key_values_old, QwenKVCache):
            if prev_length is None:
                prev_length = past_key_values_old.get_seq_length()
            absolute_indices = select_indices.to(dtype=torch.long) + prev_length
            past_key_values_old.copy_branch(absolute_indices, prev_length)
            return past_key_values_old

        old_len = Qwen25CoderEAGLE3._get_cache_seq_len(past_key_values_old)
        gather_indices = select_indices.to(dtype=torch.long) + old_len

        if isinstance(past_key_values_new, (list, tuple)):
            selected = []
            for layer_idx, layer_new in enumerate(past_key_values_new):
                if not (isinstance(layer_new, (list, tuple)) and len(layer_new) >= 2):
                    selected.append(layer_new)
                    continue

                new_k, new_v = layer_new[0], layer_new[1]
                layer_old = None
                if isinstance(past_key_values_old, (list, tuple)) and layer_idx < len(past_key_values_old):
                    layer_old = past_key_values_old[layer_idx]

                if isinstance(layer_old, (list, tuple)) and len(layer_old) >= 2:
                    prefix_k = layer_old[0][..., :old_len, :]
                    prefix_v = layer_old[1][..., :old_len, :]
                else:
                    prefix_k = new_k[..., :old_len, :]
                    prefix_v = new_v[..., :old_len, :]

                branch_k = new_k.index_select(dim=-2, index=gather_indices.to(new_k.device))
                branch_v = new_v.index_select(dim=-2, index=gather_indices.to(new_v.device))
                merged_k = torch.cat([prefix_k, branch_k], dim=-2).contiguous()
                merged_v = torch.cat([prefix_v, branch_v], dim=-2).contiguous()
                tail = list(layer_new[2:])

                if isinstance(layer_new, tuple):
                    selected.append((merged_k, merged_v, *tail))
                else:
                    selected.append([merged_k, merged_v, *tail])

            return tuple(selected) if isinstance(past_key_values_new, tuple) else selected

        return past_key_values_new

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        past_key_values=None,
        output_orig=False,
        position_ids=None,
        use_cache=True,
    ):
        with torch.inference_mode():
            outputs = self.base_model.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=use_cache,
            )

        orig_logits = self.base_model.lm_head(outputs.last_hidden_state) if output_orig else None
        eagle3_hidden = outputs.hidden_states[0]
        return outputs, orig_logits, eagle3_hidden

    def _initialize_tree(
        self,
        output_ids: torch.Tensor,
        eagle3_hidden: torch.Tensor,
        device,
        model_dtype: torch.dtype,
        logits_processor,
    ):
        draft_tokens, retrieve_indices, tree_mask, tree_position_ids = self.ea_layer.topK_genrate(
            hidden_states=eagle3_hidden,
            input_ids=output_ids,
            head=self.base_model.lm_head,
            logits_processor=logits_processor,
        )
        return (
            draft_tokens.to(device),
            retrieve_indices.to(device),
            tree_mask.to(device=device, dtype=model_dtype),
            tree_position_ids.to(device),
        )

    def _tree_decoding(
        self,
        draft_tokens: torch.Tensor,
        retrieve_indices: torch.Tensor,
        tree_mask: torch.Tensor,
        tree_position_ids: torch.Tensor,
        output_ids: torch.Tensor,
        past_key_values,
        use_cache: bool,
    ):
        position_ids = tree_position_ids + output_ids.shape[1] - 1
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)

        self.base_model.model.tree_mask = tree_mask
        try:
            if use_cache:
                verify_out = self.base_model.forward(
                    input_ids=draft_tokens,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                    use_cache=True,
                )
            else:
                # No-cache tree verification must rebuild the full prefix;
                # otherwise the draft branches are verified without prompt/history.
                prefix_len = output_ids.shape[1] - 1
                tree_mask_2d = tree_mask[0, 0] if tree_mask.dim() == 4 else tree_mask
                full_tree_mask = torch.zeros(
                    prefix_len + draft_tokens.shape[1],
                    prefix_len + draft_tokens.shape[1],
                    device=tree_mask.device,
                    dtype=tree_mask_2d.dtype,
                )
                full_tree_mask[:prefix_len, :prefix_len] = torch.tril(
                    torch.ones(prefix_len, prefix_len, device=tree_mask.device, dtype=tree_mask_2d.dtype)
                )
                full_tree_mask[prefix_len:, :prefix_len] = 1
                full_tree_mask[prefix_len:, prefix_len:] = tree_mask_2d
                self.base_model.model.tree_mask = full_tree_mask.unsqueeze(0).unsqueeze(0)
                verify_input = torch.cat([output_ids[:, :-1], draft_tokens], dim=1)
                verify_out = self.base_model.forward(
                    input_ids=verify_input,
                    use_cache=False,
                )
        finally:
            self.base_model.model.tree_mask = None

        verify_logits_all = self.base_model.lm_head(verify_out.last_hidden_state)
        if use_cache:
            eagle3_hidden_new = verify_out.hidden_states[0]
        else:
            verify_logits_all = verify_logits_all[:, -draft_tokens.shape[1]:, :]
            eagle3_hidden_new = verify_out.hidden_states[0][:, -draft_tokens.shape[1]:, :]
        past_key_values_new = verify_out.past_key_values if use_cache else None
        logits = verify_logits_all[0, retrieve_indices]
        return logits, eagle3_hidden_new, past_key_values_new

    @staticmethod
    def _evaluate_tree_posterior(
        draft_tokens: torch.Tensor,
        retrieve_indices: torch.Tensor,
        logits: torch.Tensor,
        logits_processor,
    ):
        padding = torch.zeros(1, 1, dtype=torch.long, device=draft_tokens.device) - 1
        draft_padded = torch.cat((draft_tokens, padding), dim=1)
        candidates = draft_padded[0, retrieve_indices]
        best_candidate, accept_length, sample_p = _evaluate_posterior(logits, candidates, logits_processor)
        return candidates, best_candidate, accept_length, sample_p

    def _update_inference_inputs(
        self,
        output_ids: torch.Tensor,
        candidates: torch.Tensor,
        retrieve_indices: torch.Tensor,
        best_candidate: torch.Tensor,
        accept_length: int,
        sample_p: torch.Tensor,
        logits_processor,
        past_key_values,
        past_key_values_new,
        eagle3_hidden_new: torch.Tensor,
        prev_cache_len: Optional[int] = None,
    ):
        select_indices = retrieve_indices[best_candidate, : accept_length + 1]
        retrieve_hidden_state_new = eagle3_hidden_new[:, retrieve_indices]
        accept_hidden_state_new = retrieve_hidden_state_new[:, best_candidate, : accept_length + 1]

        if accept_length > 0:
            accepted_tokens = candidates[best_candidate, 1: accept_length + 1]
            output_ids = torch.cat([output_ids, accepted_tokens.unsqueeze(0).to(output_ids.device)], dim=-1)

        if logits_processor is not None:
            bonus_token = torch.multinomial(sample_p, 1)[None]
        else:
            bonus_token = torch.argmax(sample_p)[None, None]
        bonus_token = bonus_token.to(output_ids.device)
        output_ids = torch.cat([output_ids, bonus_token], dim=-1)

        if past_key_values_new is not None:
            past_key_values = self._select_past_key_values(
                past_key_values_old=past_key_values,
                past_key_values_new=past_key_values_new,
                select_indices=select_indices,
                prev_length=prev_cache_len,
            )

        return output_ids, bonus_token, accept_hidden_state_new, past_key_values

    def _initialize_generation_cache(self, max_length: int):
        if hasattr(self, "_tree_generation_cache") and self._tree_generation_cache is not None:
            self._tree_generation_cache.reset()
            self._tree_generation_cache.max_length = max_length
            return self._tree_generation_cache

        self._tree_generation_cache = QwenKVCache(self.base_model.base_model, max_length=max_length)
        return self._tree_generation_cache
    
    def _tree_step(
        self,
        output_ids: torch.Tensor,
        new_token: torch.Tensor,        # [1, 1]
        eagle3_hidden: torch.Tensor,    # [1, 1, hidden*3]
        past_key_values,
        device,
        model_dtype: torch.dtype,
        temperature: float,
        logits_processor,
        use_cache: bool,
        log: bool,
    ):
        draft_tokens, retrieve_indices, tree_mask, tree_position_ids = self._initialize_tree(
            output_ids=output_ids,
            eagle3_hidden=eagle3_hidden,
            device=device,
            model_dtype=model_dtype,
            logits_processor=logits_processor,
        )
 
        n_draft = draft_tokens.shape[1] - 1
        prev_cache_len = self._get_cache_seq_len(past_key_values) if use_cache else None
        
        logits, eagle3_hidden_new, past_key_values_new = self._tree_decoding(
            draft_tokens=draft_tokens,
            retrieve_indices=retrieve_indices,
            tree_mask=tree_mask,
            tree_position_ids=tree_position_ids,
            output_ids=output_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        candidates, best_candidate, accept_length, sample_p = self._evaluate_tree_posterior(
            draft_tokens=draft_tokens,
            retrieve_indices=retrieve_indices,
            logits=logits,
            logits_processor=logits_processor,
        )

        output_ids, new_token, eagle3_hidden, past_key_values = self._update_inference_inputs(
            output_ids=output_ids,
            candidates=candidates,
            retrieve_indices=retrieve_indices,
            best_candidate=best_candidate,
            accept_length=accept_length,
            sample_p=sample_p,
            logits_processor=logits_processor,
            past_key_values=past_key_values if use_cache else None,
            past_key_values_new=past_key_values_new if use_cache else None,
            eagle3_hidden_new=eagle3_hidden_new,
            prev_cache_len=prev_cache_len,
        )

        n_accepted_total = accept_length + 1   # accepted draft tokens + bonus
        n_accepted_draft = accept_length
        n_proposed_draft = n_draft
        
        if log:
            print(f"  [tree] draft={n_draft} accepted={n_accepted_draft} "
                  f"total_new={n_accepted_total}")
        
        return (
            output_ids,
            new_token,
            eagle3_hidden,
            past_key_values,
            n_accepted_total,
            n_accepted_draft,
            n_proposed_draft,
        )
        
    # Chain step 
    def _chain_step(
        self,
        output_ids: torch.Tensor,
        new_token: torch.Tensor,
        eagle3_hidden: torch.Tensor,
        past_key_values,
        device,
        temperature: float,
        logits_processor,
        use_cache: bool,
        log: bool,
    ):
        draft_tokens: List[torch.Tensor] = []
        draft_hidden = eagle3_hidden
        current_tok = new_token
        draft_kv = None
 
        for _ in range(self.ea_layer.depth):
            draft_logits, draft_kv, draft_hidden_out = self.ea_layer.forward(
                hidden_states=draft_hidden,
                input_ids=current_tok,
                past_key_values=draft_kv,
                use_cache=use_cache,
                return_hidden=True,
            )
            if temperature > 1e-5 and logits_processor is not None:
                processed = logits_processor(
                    torch.zeros(1, 1, dtype=torch.long, device=device),
                    draft_logits[:, -1, :],
                )
                draft_next = torch.multinomial(F.softmax(processed, dim=-1), 1)
            else:
                draft_next = draft_logits[:, -1, :].argmax(dim=-1, keepdim=True)
 
            target_next = self.ea_layer.d2t[draft_next] if hasattr(self.ea_layer, "d2t") else draft_next
            draft_tokens.append(target_next)
            # The draft model is trained on base-model token ids. Feeding draft
            # vocab indices back into embed_tokens corrupts cached decoding.
            current_tok = target_next
            # Keep chain decoding aligned with rollout training: after the
            # first step, the draft reuses its own hidden output directly.
            draft_hidden = draft_hidden_out[:, -1:, :]
 
        if not draft_tokens:
            return output_ids, new_token, eagle3_hidden, past_key_values, 0, 0, 0
 
        draft_tensor = torch.cat(draft_tokens, dim=1)
        base_cache_len = self._get_cache_seq_len(past_key_values) if use_cache else 0
 
        if use_cache:
            verify_input = torch.cat([new_token, draft_tensor], dim=1)
            verify_outputs = self.base_model.forward(
                input_ids=verify_input,
                past_key_values=past_key_values,
                use_cache=True,
            )
        else:
            verify_input = torch.cat([output_ids, draft_tensor], dim=1)
            verify_outputs = self.base_model.forward(
                input_ids=verify_input,
                use_cache=False,
            )
 
        verify_logits_all = self.base_model.lm_head(verify_outputs.last_hidden_state)
        verify_span = draft_tensor.shape[1] + 1
        verify_logits = verify_logits_all[:, -verify_span:, :]
        past_key_values = verify_outputs.past_key_values if use_cache else None
        eagle3_hidden_new = verify_outputs.hidden_states[0][:, -verify_span:, :]
 
        accepted = 0
        for i in range(draft_tensor.shape[1]):
            if verify_logits[0, i].argmax().item() == draft_tensor[0, i].item():
                accepted += 1
            else:
                break
 
        bonus_pos = accepted
        bonus_token = verify_logits[0, bonus_pos].argmax().unsqueeze(0)
 
        if accepted > 0:
            new_tokens = torch.cat([draft_tensor[0, :accepted], bonus_token]).unsqueeze(0)
        else:
            new_tokens = bonus_token.unsqueeze(0)
 
        output_ids = torch.cat([output_ids, new_tokens], dim=1)
        new_token = new_tokens[:, -1:]
 
        if use_cache and past_key_values is not None:
            past_key_values = self._crop_past_key_values(
                past_key_values, base_cache_len + 1 + accepted
            )

        eagle3_hidden = eagle3_hidden_new[:, bonus_pos: bonus_pos + 1]
 
        if log:
            print(f"  [chain] accepted={accepted}/{len(draft_tokens)}")
 
        return output_ids, new_token, eagle3_hidden, past_key_values, new_tokens.shape[1], accepted, len(draft_tokens)

    @torch.no_grad()
    def eagenerate(
        self,
        input_ids: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 0.0,
        top_k_sampling: int = 0,
        max_new_tokens: int = 512,
        max_length: int = 4096,
        log: bool = False,
        use_tree: bool = True,
        use_cache: bool = True,
        return_stats: bool = False,
    ) -> torch.Tensor:
        logits_processor = prepare_logits_processor(temperature=temperature, top_p=top_p, top_k=top_k_sampling) if temperature > 1e-5 else None

        device = input_ids.device
        model_dtype = self.base_model.dtype
        assert input_ids.shape[0] == 1, "EAGLE-3 hiện tại chỉ hỗ trợ batch_size=1"
        input_ids = input_ids.clone()

        # Chain decode is generation-consistent with standard model-returned
        # cache tuples. Tree decode still relies on branch selection/copying,
        # which is implemented against the mutable `QwenKVCache`.
        if use_cache and use_tree:
            past_key_values = self._initialize_generation_cache(max_length=max_length)
        else:
            past_key_values = None

        outputs = self.base_model.forward(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        last_hidden = outputs.last_hidden_state[:, -1:]
        target_logits = self.base_model.lm_head(last_hidden)
        past_key_values = outputs.past_key_values if use_cache else None
        eagle3_hidden = outputs.hidden_states[0] if use_tree else outputs.hidden_states[0][:, -1:]

        if temperature > 1e-5 and logits_processor is not None:
            from torch import multinomial

            processed = logits_processor(input_ids, target_logits[:, -1, :])
            probs = F.softmax(processed, dim=-1)
            new_token = multinomial(probs, num_samples=1)
        else:
            new_token = target_logits[:, -1, :].argmax(dim=-1, keepdim=True)

        output_ids = torch.cat([input_ids, new_token], dim=1)
        new_token_count = 1
        input_len = input_ids.shape[1]
        accepted_draft_total = 0
        proposed_draft_total = 0
        iterations = 0
        consecutive_zero_accepts = 0

        try:
            while new_token_count < max_new_tokens and output_ids.shape[1] < max_length:
                if use_tree:
                    remaining_tokens = max_new_tokens - new_token_count
                    if iterations < self._cold_start_tree_iterations:
                        budget_total, budget_top_k, budget_depth = self._select_cold_start_tree_budget(
                            remaining_tokens=remaining_tokens,
                        )
                    else:
                        running_acceptance = (accepted_draft_total / proposed_draft_total) if proposed_draft_total > 0 else 1.0
                        budget_total, budget_top_k, budget_depth = self._select_tree_budget(
                            acceptance_rate=running_acceptance,
                            consecutive_zero_accepts=consecutive_zero_accepts,
                            remaining_tokens=remaining_tokens,
                        )
                    self._set_decode_budget(
                        total_tokens=budget_total,
                        top_k=budget_top_k,
                        depth=budget_depth,
                    )

                    output_ids, new_token, eagle3_hidden, past_key_values, n_accepted, accepted_draft, proposed_draft = \
                        self._tree_step(
                            output_ids=output_ids,
                            new_token=new_token,
                            eagle3_hidden=eagle3_hidden,
                            past_key_values=past_key_values,
                            device=device,
                            model_dtype=model_dtype,
                            temperature=temperature,
                            logits_processor=logits_processor,
                            use_cache=use_cache,
                            log=log,
                        )
                    consecutive_zero_accepts = consecutive_zero_accepts + 1 if accepted_draft == 0 else 0
                    new_token_count += n_accepted
                    accepted_draft_total += accepted_draft
                    proposed_draft_total += proposed_draft
                    iterations += 1

                else:  # use_tree = False
                    output_ids, new_token, eagle3_hidden, past_key_values, n_accepted, accepted_draft, proposed_draft = \
                        self._chain_step(
                            output_ids=output_ids,
                            new_token=new_token,
                            eagle3_hidden=eagle3_hidden,
                            past_key_values=past_key_values,
                            device=device,
                            temperature=temperature,
                            logits_processor=logits_processor,
                            use_cache=use_cache,
                            log=log,
                        )
                    if n_accepted == 0:
                        break
                    new_token_count += n_accepted
                    accepted_draft_total += accepted_draft
                    proposed_draft_total += proposed_draft
                    iterations += 1

                eos = self.tokenizer.eos_token_id
                if eos is not None and new_token.item() == eos:
                    break
        finally:
            self._reset_decode_budget()

        if not return_stats:
            return output_ids

        generated_tokens = int(output_ids.shape[1] - input_len)
        acceptance_rate = (accepted_draft_total / proposed_draft_total) if proposed_draft_total > 0 else 0.0
        stats = {
            "generated_tokens": generated_tokens,
            "accepted_draft_tokens": int(accepted_draft_total),
            "proposed_draft_tokens": int(proposed_draft_total),
            "acceptance_rate": float(acceptance_rate),
            "iterations": int(iterations),
            "mode": "tree" if use_tree else "chain",
        }
        return output_ids, stats

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 512, temperature: float = 0.0,
                 top_p: float = 0.0, top_k: int = 0, use_cache: bool = True, return_stats: bool = False, **kwargs):
        return self.eagenerate(
            input_ids=input_ids,
            temperature=temperature,
            top_p=top_p,
            top_k_sampling=top_k,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
            return_stats=return_stats,
            **kwargs,
        )

    def count_parameters(self) -> dict:
        base_params = sum(p.numel() for p in self.base_model.parameters())
        draft_params = sum(p.numel() for p in self.ea_layer.parameters())
        trainable_draft = sum(p.numel() for p in self.ea_layer.parameters() if p.requires_grad)
        return {
            "base_model": base_params,
            "draft_model": draft_params,
            "draft_trainable": trainable_draft,
            "total": base_params + draft_params,
        }

def load_qwen25_coder_eagle3(
    model_size: str,
    eagle3_path: str,
    base_model_path: Optional[str] = None,
    device_map: str = "auto",
    torch_dtype=torch.bfloat16,
    total_token: Optional[int] = None,
    top_k: Optional[int] = None,
    depth: Optional[int] = None,
    threshold: Optional[float] = None,
    use_gating: Optional[bool] = None,
    gating_mode: Optional[str] = None,
    gating_reduction_factor: Optional[int] = None,
    gating_gate_on_layer: Optional[str] = None,
    gating_init_res_scale: Optional[float] = None,
    gating_init_proj_from_fc_chunks: Optional[bool] = None,
    **kwargs,
) -> Qwen25CoderEAGLE3:
    if model_size not in QWEN25_CODER_CONFIGS:
        raise ValueError(f"model_size '{model_size}' không hỗ trợ. Các lựa chọn: {list(QWEN25_CODER_CONFIGS.keys())}")

    config = QWEN25_CODER_CONFIGS[model_size]
    if base_model_path is None:
        base_model_path = config["model_name"]

    spec = get_eagle3_spec(model_size)
    if total_token is None:
        total_token = spec["total_tokens"]
    if top_k is None:
        top_k = spec["top_k"]
    if depth is None:
        depth = spec["depth"]
    if threshold is None:
        threshold = spec["threshold"]

    return Qwen25CoderEAGLE3.from_pretrained(
        base_model_path=base_model_path,
        eagle3_model_path=eagle3_path,
        total_token=total_token,
        torch_dtype=torch_dtype,
        device_map=device_map,
        top_k=top_k,
        depth=depth,
        threshold=threshold,
        use_gating=use_gating,
        gating_mode=gating_mode,
        gating_reduction_factor=gating_reduction_factor,
        gating_gate_on_layer=gating_gate_on_layer,
        gating_init_res_scale=gating_init_res_scale,
        gating_init_proj_from_fc_chunks=gating_init_proj_from_fc_chunks,
        **kwargs,
    )
