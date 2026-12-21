from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

if TYPE_CHECKING:
    from .core import BatchMetadata, RaggedBatch
    from .kv_cache import NaiveKVCache, SlotKVCache


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama, Qwen2, Qwen3).

    Input / Output shape: [..., hidden_size]
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin table for standard NeoX-style half-split RoPE.

    Table shape: [max_position_embeddings, head_dim]
    """

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_pos, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up cos/sin for explicit token positions.

        Args:
            positions: [B, T] integer token positions
        Returns:
            cos, sin: each [B, 1, T, head_dim] (broadcastable over heads)
        """
        cos = self.cos_cached[positions].unsqueeze(1).to(dtype)
        sin = self.sin_cached[positions].unsqueeze(1).to(dtype)
        return cos, sin

    def get_cos_sin_1d(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up cos/sin for flat 1-D ragged positions.

        Args:
            positions: [N_tokens] integer token positions
        Returns:
            cos, sin: each [N_tokens, 1, head_dim] (broadcastable over [N_tokens, num_heads, d])
        """
        cos = self.cos_cached[positions].unsqueeze(1).to(dtype)
        sin = self.sin_cached[positions].unsqueeze(1).to(dtype)
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to Q [B, n_q, T, d] and K [B, n_kv, T, d]."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class Attention(nn.Module):
    """Multi-Head / Grouped-Query / Multi-Query Attention with optional KV cache.

    Note: In M0 we keep q/k/v projections separate so Hugging Face checkpoints load
    directly. Production serving engines typically fuse them into one QKV GEMM.
    """

    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_q_heads = config.num_q_heads
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(config.head_dim)

        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_q_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_q_heads * config.head_dim,
            config.hidden_size,
            bias=False,
        )

        # Qwen3 applies per-head RMSNorm to Q and K before RoPE
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: NaiveKVCache | None = None,
    ) -> torch.Tensor:
        """
        Shapes:
            x:   [B, T, H]       (prefill: T = prompt_len; decode: T = 1)
            cos: [B, 1, T, d]
            sin: [B, 1, T, d]
        Returns:
            out: [B, T, H]
        """
        bsz, seq_len, _ = x.shape

        # 1. Project Q, K, V and split into heads
        q = self.q_proj(x).view(bsz, seq_len, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        # Transpose to [B, num_heads, T, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 2. Apply RoPE using each token's absolute position
        q, k = apply_rope(q, k, cos, sin)

        # 3. Append new K, V to KV cache (if enabled) and retrieve full K, V history
        #    k_full, v_full shape: [B, n_kv, S_kv, d] where S_kv = past_len + T
        if kv_cache is not None:
            k_full, v_full = kv_cache.update(self.layer_id, k, v)
        else:
            k_full, v_full = k, v

        kv_len = k_full.shape[2]
        past_len = kv_len - seq_len

        # 4. Expand KV heads for GQA/MQA: [B, n_kv, S_kv, d] -> [B, n_q, S_kv, d]
        if self.num_kv_groups > 1:
            k_attn = k_full.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v_full.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn, v_attn = k_full, v_full

        # 5. Scaled Dot-Product Attention
        #    - Decode (T == 1): the single new query attends to ALL kv_len past tokens -> no mask needed.
        #    - Prefill from 0 (past_len == 0): standard lower-triangular causal mask.
        #    - Chunked / multi-turn prefill (T > 1 and past_len > 0): query at offset i attends to [0 .. past_len + i].
        if seq_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, is_causal=False, scale=self.scale
            )
        elif past_len == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, is_causal=True, scale=self.scale
            )
        else:
            q_idx = torch.arange(past_len, kv_len, device=x.device)[:, None]  # [T, 1]
            k_idx = torch.arange(0, kv_len, device=x.device)[None, :]  # [1, S_kv]
            causal_mask = k_idx <= q_idx  # [T, S_kv] bool: True means attend
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, scale=self.scale
            )

        # 6. Merge heads [B, n_q, T, d] -> [B, T, n_q * d] and project back to H
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out)

    def _sdpa_single(
        self,
        q: torch.Tensor,
        k_full: torch.Tensor,
        v_full: torch.Tensor,
        past_len: int,
    ) -> torch.Tensor:
        """Run GQA/MQA attention for one unbatched request.

        Args:
            q:      [n_q, q_len, d]
            k_full: [n_kv, kv_len, d]  (where kv_len = past_len + q_len)
            v_full: [n_kv, kv_len, d]
        Returns:
            out:    [q_len, n_q, d]
        """
        q_len = q.shape[1]
        kv_len = k_full.shape[1]

        if self.num_kv_groups > 1:
            k_attn = k_full.repeat_interleave(self.num_kv_groups, dim=0)
            v_attn = v_full.repeat_interleave(self.num_kv_groups, dim=0)
        else:
            k_attn, v_attn = k_full, v_full

        # Add dummy batch dim=1 for F.scaled_dot_product_attention: [1, n_q, L, d]
        q_4d = q.unsqueeze(0)
        k_4d = k_attn.unsqueeze(0)
        v_4d = v_attn.unsqueeze(0)

        if q_len == 1:
            # Decode token attends to all kv_len past tokens -> no causal mask needed
            out = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, is_causal=False, scale=self.scale)
        elif past_len == 0:
            # Fresh prefill starting at position 0 -> standard lower-triangular causal mask
            out = F.scaled_dot_product_attention(q_4d, k_4d, v_4d, is_causal=True, scale=self.scale)
        else:
            # Chunked prefill: query at offset i (abs pos past_len + i) attends to [0 .. past_len + i]
            q_idx = torch.arange(past_len, kv_len, device=q.device)[:, None]  # [q_len, 1]
            k_idx = torch.arange(0, kv_len, device=q.device)[None, :]         # [1, kv_len]
            causal_mask = k_idx <= q_idx                                      # [q_len, kv_len]
            out = F.scaled_dot_product_attention(
                q_4d, k_4d, v_4d, attn_mask=causal_mask, scale=self.scale
            )

        return out.squeeze(0).transpose(0, 1)  # [q_len, n_q, d]

    def forward_ragged(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: BatchMetadata,
        kv_cache: SlotKVCache,
    ) -> torch.Tensor:
        """Ragged 1-D attention mixing prefill, chunked prefill, and decode in one pass.

        Shapes:
            x:   [N_tokens, H]
            cos: [N_tokens, 1, d]
            sin: [N_tokens, 1, d]
        Returns:
            out: [N_tokens, H]
        """
        n_tokens = x.shape[0]

        # 1. Single packed GEMM across ALL N tokens (zero padding!)
        q = self.q_proj(x).view(n_tokens, self.num_q_heads, self.head_dim)
        k = self.k_proj(x).view(n_tokens, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(n_tokens, self.num_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        # 2. Single flat RoPE across all N tokens using each token's explicit position
        q, k = apply_rope(q, k, cos, sin)

        # 3. Per-request KV write + attention using CSR boundaries cu_seqlens_q
        attn_out = torch.empty((n_tokens, self.num_q_heads, self.head_dim), dtype=q.dtype, device=q.device)
        for i in range(meta.num_reqs):
            start = meta.cu_seqlens_q[i]
            end = meta.cu_seqlens_q[i + 1]
            slot_idx = meta.slot_ids[i]
            past_len = meta.past_lens[i]

            q_i = q[start:end].transpose(0, 1)  # [n_q, q_len, d]
            k_i = k[start:end].transpose(0, 1)  # [n_kv, q_len, d]
            v_i = v[start:end].transpose(0, 1)  # [n_kv, q_len, d]

            k_full, v_full = kv_cache.write_and_get(self.layer_id, slot_idx, past_len, k_i, v_i)
            attn_out[start:end] = self._sdpa_single(q_i, k_full, v_full, past_len)

        # 4. Single packed output projection across ALL N tokens
        return self.o_proj(attn_out.reshape(n_tokens, self.num_q_heads * self.head_dim))


class SwiGLUMLP(nn.Module):
    """Gated MLP: down_proj(SiLU(gate_proj(x)) * up_proj(x)).

    Shapes: [B, T, H] -> [B, T, I] -> [B, T, H]
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_id: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer_id)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: NaiveKVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_ragged(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: BatchMetadata,
        kv_cache: SlotKVCache,
    ) -> torch.Tensor:
        """All norms and SwiGLU MLP run in one flat [N_tokens, H] pass without padding."""
        x = x + self.self_attn.forward_ragged(self.input_layernorm(x), cos, sin, meta, kv_cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class CausalLM(nn.Module):
    """Minimal Llama / Qwen2 / Qwen3 causal language model in raw PyTorch."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, layer_id=i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.rotary = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
        )

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: NaiveKVCache | None = None,
        *,
        last_only: bool = True,
    ) -> torch.Tensor:
        """Run one forward pass (either prefill or decode).

        Args:
            input_ids: [B, T] int64 token IDs
            positions: [B, T] int64 absolute positions
            kv_cache:  optional NaiveKVCache updated in-place across all layers
            last_only: if True, only run lm_head on the final token of each sequence
                       -> returns [B, vocab_size]. Otherwise returns [B, T, vocab_size].
        """
        x = self.embed_tokens(input_ids)  # [B, T, H]
        cos, sin = self.rotary.get_cos_sin(positions, dtype=x.dtype)

        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache=kv_cache)

        x = self.norm(x)  # [B, T, H]
        if last_only:
            # Serving optimization: during prefill we only need logits for the last prompt token!
            return self.lm_head(x[:, -1, :])  # [B, vocab_size]
        return self.lm_head(x)  # [B, T, vocab_size]

    @torch.inference_mode()
    def forward_ragged(
        self,
        batch: RaggedBatch,
        kv_cache: SlotKVCache,
    ) -> torch.Tensor:
        """Run one ragged forward pass across mixed prefill/decode requests.

        Returns:
            logits: [num_samples, vocab_size] ONLY for requests with `will_sample=True`
                    (skipping intermediate prefill chunks completely).
        """
        meta = batch.metadata
        x = self.embed_tokens(batch.input_ids)  # [N_tokens, H]
        cos, sin = self.rotary.get_cos_sin_1d(batch.positions, dtype=x.dtype)  # [N_tokens, 1, d]

        for layer in self.layers:
            x = layer.forward_ragged(x, cos, sin, meta, kv_cache)

        x = self.norm(x)  # [N_tokens, H]
        if not meta.sample_token_indices:
            return torch.empty((0, self.config.vocab_size), dtype=x.dtype, device=x.device)

        idx = torch.tensor(meta.sample_token_indices, dtype=torch.long, device=x.device)
        return self.lm_head(x.index_select(0, idx))  # [num_samples, V]

    @classmethod
    def from_hf_pretrained(
        cls,
        model_name_or_path: str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> CausalLM:
        """Load weights from a Hugging Face Llama / Qwen2 / Qwen3 checkpoint."""
        from transformers import AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, torch_dtype=dtype
        )
        config = ModelConfig.from_hf_config(hf_model.config)
        model = cls(config).to(device=device, dtype=dtype)

        hf_sd = hf_model.state_dict()
        mapped: dict[str, torch.Tensor] = {}
        for k, v in hf_sd.items():
            # Strip Hugging Face's "model." wrapper prefix to match our flat CausalLM attributes
            new_k = k[len("model.") :] if k.startswith("model.") else k
            mapped[new_k] = v

        if config.tie_word_embeddings and "lm_head.weight" not in mapped:
            mapped["lm_head.weight"] = mapped["embed_tokens.weight"]

        missing, unexpected = model.load_state_dict(mapped, strict=False)
        # Rotary buffers are non-persistent and precomputed locally
        missing = [m for m in missing if not m.startswith("rotary.")]
        if missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch loading {model_name_or_path}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        model.eval()
        return model
