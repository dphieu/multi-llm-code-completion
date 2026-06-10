from typing import Dict, Optional

import torch
import torch.nn.functional as F
from transformers.integrations.deepspeed import HfDeepSpeedConfig

try:
    from ..qwen_base import KVQwen25ForCausalLM
    from ..qwen_draft import EAGLE3DraftModel
except ImportError:
    from qwen_base import KVQwen25ForCausalLM
    from qwen_draft import EAGLE3DraftModel

def _resolve_dtype(dtype_name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]

def _shift_left_with_zero(tensor: torch.Tensor) -> torch.Tensor:
    zero_tail = torch.zeros_like(tensor[:, -1:])
    return torch.cat((tensor[:, 1:], zero_tail), dim=1)

class Qwen25FimDraftModel(EAGLE3DraftModel):
    def __init__(
        self,
        config,
        training_config: Dict,
        path: str,
        ds_config: Optional[Dict] = None,
        load_head: bool = False,
    ):
        super().__init__(
            config=config,
            bias=False,
            total_tokens=int(training_config.get("total_tokens", 60)),
            depth=int(training_config.get("depth", 7)),
            top_k=int(training_config.get("top_k", 10)),
            threshold=float(training_config.get("threshold", 1.0)),
            path=path,
            load_emb=True,
            tie_word_embeddings=bool(getattr(config, "tie_word_embeddings", False)),
        )
        self.length = int(training_config.get("train_time_test_steps", 7))
        self.gradient_checkpointing = bool(training_config.get("gradient_checkpoint", True))
        self.training_config = dict(training_config)
        self._dschf = None
        if ds_config is not None and ds_config.get("zero_optimization", {}).get("stage") == 3:
            self._dschf = HfDeepSpeedConfig(ds_config)

        target_dtype = _resolve_dtype(training_config.get("target_dtype", "float16"))
        self.target_model = KVQwen25ForCausalLM.from_pretrained(
            path,
            torch_dtype=target_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=bool(training_config.get("trust_remote_code", False)),
            feature_layer_indices=training_config.get("feature_layer_indices"),
        )
        self.target_model.eval()
        for param in self.target_model.parameters():
            param.requires_grad = False

        if load_head and self.config.draft_vocab_size == self.config.vocab_size:
            self.lm_head.weight.data.copy_(self.target_model.lm_head.weight.detach().to(self.lm_head.weight.dtype))

    def _compute_step_loss(
        self,
        target_hidden: torch.Tensor,
        target_logits: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        step_idx: int,
    ) -> Dict[str, torch.Tensor]:
        if input_ids.shape[1] <= 1:
            z = torch.tensor(0.0, device=input_ids.device, dtype=target_hidden.dtype)
            return {"loss": z, "acc": z}

        cur_ids = _shift_left_with_zero(input_ids)
        cur_attn = attention_mask
        cur_mask = loss_mask
        cur_hidden = target_hidden
        cur_target = _shift_left_with_zero(target_logits)
        loss = None
        acc = None

        for rollout_idx in range(step_idx + 1):
            if cur_ids.shape[1] <= 1:
                z = torch.tensor(0.0, device=input_ids.device, dtype=target_hidden.dtype)
                return {"loss": z, "acc": z}

            draft_logits, _, hidden_out = super().forward(
                hidden_states=cur_hidden,
                input_ids=cur_ids,
                attention_mask=cur_attn,
                cache_hidden=None,
                use_cache=False,
                return_hidden=True,
                return_pre_norm_hidden=True,
            )

            if self.config.draft_vocab_size == self.config.vocab_size:
                reduced_target_logits = cur_target
                reduced_target_ids = cur_target.argmax(dim=-1)
                position_mask = cur_mask
            else:
                kept_token_ids = self.d2t.to(cur_target.device)
                reduced_target_logits = cur_target.index_select(dim=-1, index=kept_token_ids)
                target_max_token = cur_target.argmax(dim=-1)
                reduced_target_ids = self.t2d.to(target_max_token.device)[target_max_token]
                valid_target_mask = (reduced_target_ids >= 0).to(cur_mask.dtype)
                position_mask = cur_mask * valid_target_mask

            target_p = F.softmax(reduced_target_logits, dim=-1).detach()
            log_probs = F.log_softmax(draft_logits, dim=-1)
            token_loss = -(target_p * log_probs).sum(dim=-1)
            denom = position_mask.sum() + 1e-10
            loss = (token_loss * position_mask).sum() / denom

            with torch.no_grad():
                pred = draft_logits.argmax(dim=-1)
                acc = (((pred == reduced_target_ids).float()) * position_mask).sum() / denom

            if rollout_idx != step_idx:
                cur_hidden = hidden_out
                cur_ids = _shift_left_with_zero(cur_ids)
                cur_mask = _shift_left_with_zero(cur_mask)
                cur_target = _shift_left_with_zero(cur_target)

        return {"loss": loss, "acc": acc}

    def forward(
        self,
        input_ids,
        attention_mask: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        **_: Dict,
    ):
        with torch.no_grad():
            outputs = self.target_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            target_hidden = outputs.hidden_states[0]
            target_logits = self.target_model.lm_head(
                outputs.last_hidden_state.to(self.target_model.lm_head.weight.dtype)
            )

        plosses = []
        acces = []
        for idx in range(self.length):
            out = self._compute_step_loss(
                target_hidden=target_hidden,
                target_logits=target_logits,
                input_ids=input_ids,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
                step_idx=idx,
            )
            plosses.append(out["loss"])
            acces.append(float(out["acc"].item()))

        return plosses, [], acces
