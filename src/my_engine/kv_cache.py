from __future__ import annotations

import torch

from .config import ModelConfig


class NaiveKVCache:
    """Milestone 0: Pre-allocated contiguous KV cache.

    Layout per tensor (K and V):
        [num_layers, batch_size, num_kv_heads, max_seq_len, head_dim]

    Why this is "naive" (and what Milestone 2 Paged KV Cache will fix):
    1. Reserves `max_seq_len` slots up front for every request even if it finishes early
       -> internal memory fragmentation.
    2. Requires each sequence's KV to sit in one contiguous slice -> cannot dynamically
       share prefix blocks across requests (Milestone 3 Radix Cache).
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        batch_size: int,
        max_seq_len: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            config.num_layers,
            batch_size,
            config.num_kv_heads,
            max_seq_len,
            config.head_dim,
        )
        self.k_cache = torch.empty(shape, dtype=dtype, device=self.device)
        self.v_cache = torch.empty(shape, dtype=dtype, device=self.device)
        # Track filled length independently per layer so all layers write the exact same slice
        self._layer_lens = [0] * config.num_layers

    @property
    def seq_len(self) -> int:
        return self._layer_lens[0]

    @property
    def allocated_bytes(self) -> int:
        return (self.k_cache.numel() + self.v_cache.numel()) * self.k_cache.element_size()

    @property
    def utilization(self) -> float:
        return self.seq_len / self.max_seq_len if self.max_seq_len > 0 else 0.0

    def reset(self) -> None:
        self._layer_lens = [0] * self.config.num_layers

    def update(
        self,
        layer_id: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V tokens into the contiguous buffer and return views up to `end`.

        Args:
            layer_id: transformer layer index
            k_new:    [B, num_kv_heads, T, head_dim]
            v_new:    [B, num_kv_heads, T, head_dim]
        Returns:
            (k_full, v_full): each [B, num_kv_heads, past_len + T, head_dim]
        """
        new_tokens = k_new.shape[2]
        start = self._layer_lens[layer_id]
        end = start + new_tokens
        if end > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow at layer {layer_id}: needed {end} slots, "
                f"max_seq_len={self.max_seq_len}"
            )

        self.k_cache[layer_id, :, :, start:end, :] = k_new
        self.v_cache[layer_id, :, :, start:end, :] = v_new
        self._layer_lens[layer_id] = end

        return (
            self.k_cache[layer_id, :, :, :end, :],
            self.v_cache[layer_id, :, :, :end, :],
        )
