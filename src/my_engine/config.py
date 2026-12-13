from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Architecture config compatible with Llama-3, Qwen2/2.5, and Qwen3 dense models."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 4096
    attention_bias: bool = False  # True for Qwen2/2.5 QKV projections
    qk_norm: bool = False  # True for Qwen3 per-head Q/K RMSNorm
    tie_word_embeddings: bool = True
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_q_heads ({self.num_q_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )

    @property
    def num_kv_groups(self) -> int:
        """How many query heads share each KV head (1 = MHA, >1 = GQA, num_q_heads = MQA)."""
        return self.num_q_heads // self.num_kv_heads

    @classmethod
    def tiny(
        cls,
        *,
        vocab_size: int = 1024,
        hidden_size: int = 256,
        intermediate_size: int = 688,
        num_layers: int = 4,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 32,
        max_position_embeddings: int = 2048,
        qk_norm: bool = False,
        attention_bias: bool = False,
        tie_word_embeddings: bool = True,
        eos_token_id: int | None = 2,
    ) -> ModelConfig:
        """Fast synthetic GQA config for local unit tests and benchmarks."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_position_embeddings,
            qk_norm=qk_norm,
            attention_bias=attention_bias,
            tie_word_embeddings=tie_word_embeddings,
            eos_token_id=eos_token_id,
        )

    @classmethod
    def from_hf_config(cls, hf_cfg: Any) -> ModelConfig:
        """Convert a Hugging Face LlamaConfig / Qwen2Config / Qwen3Config."""
        model_type = getattr(hf_cfg, "model_type", "")
        num_q_heads = hf_cfg.num_attention_heads
        num_kv_heads = getattr(hf_cfg, "num_key_value_heads", num_q_heads)
        head_dim = getattr(hf_cfg, "head_dim", None) or (hf_cfg.hidden_size // num_q_heads)

        # transformers v5 may store rope_theta inside rope_parameters
        rope_theta = getattr(hf_cfg, "rope_theta", None)
        if rope_theta is None:
            rope_params = getattr(hf_cfg, "rope_parameters", None) or {}
            rope_theta = rope_params.get("rope_theta", 10000.0)

        eos = getattr(hf_cfg, "eos_token_id", None)
        if isinstance(eos, list):
            eos = eos[0] if eos else None

        return cls(
            vocab_size=hf_cfg.vocab_size,
            hidden_size=hf_cfg.hidden_size,
            intermediate_size=hf_cfg.intermediate_size,
            num_layers=hf_cfg.num_hidden_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rms_norm_eps=getattr(hf_cfg, "rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            max_position_embeddings=getattr(hf_cfg, "max_position_embeddings", 4096),
            attention_bias=bool(
                getattr(hf_cfg, "attention_bias", model_type == "qwen2")
            ),
            qk_norm=(model_type == "qwen3"),
            tie_word_embeddings=bool(getattr(hf_cfg, "tie_word_embeddings", True)),
            eos_token_id=eos,
        )


@dataclass
class SamplingParams:
    """Per-request decoding and sampling configuration."""

    temperature: float = 0.0
    top_k: int = -1
    top_p: float = 1.0
    max_new_tokens: int = 64
    ignore_eos: bool = False

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0.0 or self.top_k == 1
