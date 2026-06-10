import json
import os

QWEN25_CODER_CONFIGS = {
    "1.5B": {
        "model_name": "Qwen/Qwen2.5-Coder-1.5B",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
        "draft_vocab_size": 32000,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "pretraining_tp": 1,
        "tie_word_embeddings": True,
        "eagle3_spec": {
            "total_tokens": 32,
            "depth": 5,
            "top_k": 8,
            "threshold": 1.0,
        },
    },
    "3B": {
        "model_name": "Qwen/Qwen2.5-Coder-3B",
        "hidden_size": 2048,
        "intermediate_size": 11008,
        "num_hidden_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
        "draft_vocab_size": 32000,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "pretraining_tp": 1,
        "tie_word_embeddings": True,
        "eagle3_spec": {
            "total_tokens": 32,
            "depth": 5,
            "top_k": 8,
            "threshold": 1.0,
        },
    },
    "7B": {
        "model_name": "Qwen/Qwen2.5-Coder-7B",
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "vocab_size": 152064,
        "draft_vocab_size": 32000,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "pretraining_tp": 1,
        "tie_word_embeddings": False,
        "eagle3_spec": {
            "total_tokens": 32,
            "depth": 5,
            "top_k": 8,
            "threshold": 1.0,
        },
    },
    "14B": {
        "model_name": "Qwen/Qwen2.5-Coder-14B",
        "hidden_size": 5120,
        "intermediate_size": 13824,
        "num_hidden_layers": 48,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 152064,
        "draft_vocab_size": 32000,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "hidden_act": "silu",
        "max_position_embeddings": 32768,
        "pretraining_tp": 1,
        "tie_word_embeddings": False,
        "eagle3_spec": {
            "total_tokens": 32,
            "depth": 5,
            "top_k": 8,
            "threshold": 1.0,
        },
    },
}


def get_eagle3_spec(model_size: str) -> dict:
    if model_size not in QWEN25_CODER_CONFIGS:
        raise ValueError(f"Unsupported model_size={model_size}. Choices: {list(QWEN25_CODER_CONFIGS.keys())}")
    spec = QWEN25_CODER_CONFIGS[model_size].get("eagle3_spec", {})
    return {
        "total_tokens": int(spec.get("total_tokens", 60)),
        "depth": int(spec.get("depth", 8)),
        "top_k": int(spec.get("top_k", 10)),
        "threshold": float(spec.get("threshold", 1.0)),
    }


class EAGLE3Config:
    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 3584,
        intermediate_size: int = 18944,
        num_hidden_layers: int = 1,
        num_attention_heads: int = 28,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 131072,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1000000.0,
        draft_vocab_size: int = 151936,
        bias: bool = False,
        pretraining_tp: int = 1,
        tie_word_embeddings: bool = False,
        use_gating: bool = False,
        gating_mode: str = "residual",
        gating_reduction_factor: int = 16,
        gating_gate_on_layer: str = "late",
        gating_init_res_scale: float = 0.0,
        gating_init_proj_from_fc_chunks: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.draft_vocab_size = draft_vocab_size
        self.bias = bias
        self.pretraining_tp = pretraining_tp
        self.tie_word_embeddings = tie_word_embeddings
        self.use_gating = use_gating
        self.gating_mode = gating_mode
        self.gating_reduction_factor = gating_reduction_factor
        self.gating_gate_on_layer = gating_gate_on_layer
        self.gating_init_res_scale = gating_init_res_scale
        self.gating_init_proj_from_fc_chunks = gating_init_proj_from_fc_chunks
        self.pad_token_id = kwargs.get("pad_token_id", None)

    @classmethod
    def from_model_config(cls, model_config, **kwargs):
        head_dim = getattr(
            model_config,
            "head_dim",
            model_config.hidden_size // model_config.num_attention_heads,
        )
        return cls(
            vocab_size=model_config.vocab_size,
            hidden_size=model_config.hidden_size,
            intermediate_size=model_config.intermediate_size,
            num_hidden_layers=1,
            num_attention_heads=model_config.num_attention_heads,
            num_key_value_heads=model_config.num_key_value_heads,
            head_dim=head_dim,
            hidden_act=getattr(model_config, "hidden_act", "silu"),
            max_position_embeddings=model_config.max_position_embeddings,
            rms_norm_eps=model_config.rms_norm_eps,
            rope_theta=getattr(model_config, "rope_theta", 1000000.0),
            draft_vocab_size=kwargs.get("draft_vocab_size", model_config.vocab_size),
            bias=kwargs.get("bias", False),
            tie_word_embeddings=model_config.tie_word_embeddings,
            use_gating=kwargs.get("use_gating", False),
            gating_mode=kwargs.get("gating_mode", "residual"),
            gating_reduction_factor=kwargs.get("gating_reduction_factor", 16),
            gating_gate_on_layer=kwargs.get("gating_gate_on_layer", "late"),
            gating_init_res_scale=kwargs.get("gating_init_res_scale", 0.0),
            gating_init_proj_from_fc_chunks=kwargs.get("gating_init_proj_from_fc_chunks", False),
            pad_token_id=getattr(model_config, "pad_token_id", None),
        )

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        config_dict = {
            "architectures": ["EAGLE3DraftModel"],
            "model_type": "eagle3_qwen25",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "hidden_act": self.hidden_act,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "rope_theta": self.rope_theta,
            "draft_vocab_size": self.draft_vocab_size,
            "bias": self.bias,
            "pretraining_tp": self.pretraining_tp,
            "tie_word_embeddings": self.tie_word_embeddings,
            "use_gating": self.use_gating,
            "gating_mode": self.gating_mode,
            "gating_reduction_factor": self.gating_reduction_factor,
            "gating_gate_on_layer": self.gating_gate_on_layer,
            "gating_init_res_scale": self.gating_init_res_scale,
            "gating_init_proj_from_fc_chunks": self.gating_init_proj_from_fc_chunks,
            "pad_token_id": self.pad_token_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(**{k: v for k, v in config_dict.items() if k not in ("architectures", "model_type")})
