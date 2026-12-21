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


class SlotKVCache:
    """Milestone 1: Multi-request KV cache with reusable request slots.

    Layout per tensor (K and V):
        [num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim]

    Compared to M0's NaiveKVCache:
    - Each running request owns one `slot_idx` in `[0, max_batch_size)` and advances
      independently by its own `past_len` and `q_len` (supporting mixed prefill + decode).
    - Finished requests immediately return their `slot_idx` to the free list so waiting
      requests can enter on the very next iteration (continuous batching).

    Remaining limitation (solved in Milestone 2 Paged KV Cache):
    - Each active slot still reserves a full contiguous `max_seq_len` row even if the
      request only needs 50 tokens.
    """

    def __init__(
        self,
        config: ModelConfig,
        *,
        max_batch_size: int,
        max_seq_len: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.config = config
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dtype = dtype

        shape = (
            config.num_layers,
            max_batch_size,
            config.num_kv_heads,
            max_seq_len,
            config.head_dim,
        )
        self.k_cache = torch.empty(shape, dtype=dtype, device=self.device)
        self.v_cache = torch.empty(shape, dtype=dtype, device=self.device)
        # Stack of available slot indices (pop smallest first for deterministic tests)
        self._free_slots: list[int] = list(range(max_batch_size - 1, -1, -1))
        self._active_slots: set[int] = set()

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def num_active_slots(self) -> int:
        return len(self._active_slots)

    def allocate_slot(self) -> int:
        if not self._free_slots:
            raise RuntimeError("No free KV cache slots available")
        slot_idx = self._free_slots.pop()
        self._active_slots.add(slot_idx)
        return slot_idx

    def free_slot(self, slot_idx: int) -> None:
        if slot_idx not in self._active_slots:
            raise ValueError(f"Slot {slot_idx} is not currently active")
        self._active_slots.remove(slot_idx)
        self._free_slots.append(slot_idx)

    def write_and_get(
        self,
        layer_id: int,
        slot_idx: int,
        past_len: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one request's new K/V tokens into its slot and return full prefix views.

        Args:
            layer_id: transformer layer index
            slot_idx: request's KV slot index in [0, max_batch_size)
            past_len: number of tokens already cached in this slot before this step
            k_new:    [num_kv_heads, q_len, head_dim]
            v_new:    [num_kv_heads, q_len, head_dim]
        Returns:
            (k_full, v_full): each [num_kv_heads, past_len + q_len, head_dim]
        """
        q_len = k_new.shape[1]
        end = past_len + q_len
        if end > self.max_seq_len:
            raise ValueError(
                f"Slot {slot_idx} overflow at layer {layer_id}: needed {end} tokens, "
                f"max_seq_len={self.max_seq_len}"
            )

        self.k_cache[layer_id, slot_idx, :, past_len:end, :] = k_new
        self.v_cache[layer_id, slot_idx, :, past_len:end, :] = v_new
        return (
            self.k_cache[layer_id, slot_idx, :, :end, :],
            self.v_cache[layer_id, slot_idx, :, :end, :],
        )
