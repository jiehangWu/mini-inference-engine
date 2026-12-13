from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .config import SamplingParams
from .kv_cache import NaiveKVCache
from .model import CausalLM
from .sampler import sample_next_token


def sync_device(device: torch.device) -> None:
    """Block CPU until queued GPU/MPS work finishes so wall-clock timings are accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class GenerationResult:
    """Output tokens and serving-style latency metrics for one generation run."""

    output_ids: list[int]
    prompt_len: int
    ttft_ms: float
    tpot_ms: float
    total_ms: float
    per_step_ms: list[float]

    @property
    def num_generated(self) -> int:
        return len(self.output_ids)

    @property
    def decode_tokens_per_sec(self) -> float:
        if self.tpot_ms <= 0.0:
            return 0.0
        return 1000.0 / self.tpot_ms

    @property
    def total_tokens_per_sec(self) -> float:
        if self.total_ms <= 0.0:
            return 0.0
        return self.num_generated / (self.total_ms / 1000.0)


class BaselineEngine:
    """Milestone 0 single-request engine comparing naive recompute vs. KV-cached decode."""

    def __init__(self, model: CausalLM) -> None:
        self.model = model
        self.model.eval()
        self.config = model.config
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    @torch.inference_mode()
    def generate_no_cache(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        *,
        generator: torch.Generator | None = None,
    ) -> GenerationResult:
        """Naive autoregressive loop WITHOUT a KV cache.

        Every decode step re-runs the entire sequence [0 .. prompt_len + step],
        making total work O((L + T)^2) across T generated tokens.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        seq = list(prompt_ids)
        generated: list[int] = []
        per_step_ms: list[float] = []

        sync_device(self.device)
        t_start = time.perf_counter()

        for _ in range(params.max_new_tokens):
            sync_device(self.device)
            t_step = time.perf_counter()

            input_ids = torch.tensor([seq], dtype=torch.long, device=self.device)  # [1, cur_len]
            positions = torch.arange(len(seq), dtype=torch.long, device=self.device).unsqueeze(0)
            logits = self.model(input_ids, positions, kv_cache=None, last_only=True)  # [1, V]
            next_token = int(sample_next_token(logits, params, generator=generator).item())

            sync_device(self.device)
            per_step_ms.append((time.perf_counter() - t_step) * 1000.0)

            generated.append(next_token)
            seq.append(next_token)
            if (
                not params.ignore_eos
                and self.config.eos_token_id is not None
                and next_token == self.config.eos_token_id
            ):
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = per_step_ms[0] if per_step_ms else 0.0
        decode_steps = per_step_ms[1:]
        tpot_ms = sum(decode_steps) / len(decode_steps) if decode_steps else 0.0

        return GenerationResult(
            output_ids=generated,
            prompt_len=len(prompt_ids),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_ms=total_ms,
            per_step_ms=per_step_ms,
        )

    @torch.inference_mode()
    def generate_with_cache(
        self,
        prompt_ids: list[int],
        params: SamplingParams,
        *,
        generator: torch.Generator | None = None,
    ) -> GenerationResult:
        """Two-phase generation WITH a pre-allocated contiguous NaiveKVCache.

        Phase 1 (Prefill): Feed all prompt tokens at once [1, L] -> fill KV cache [0..L) -> sample token 0.
        Phase 2 (Decode):  Feed 1 token at a time [1, 1] at position `cur_pos` -> append 1 KV slot -> sample.
        """
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")

        max_seq_len = len(prompt_ids) + params.max_new_tokens
        kv_cache = NaiveKVCache(
            self.config,
            batch_size=1,
            max_seq_len=max_seq_len,
            device=self.device,
            dtype=self.dtype,
        )

        generated: list[int] = []
        per_step_ms: list[float] = []

        sync_device(self.device)
        t_start = time.perf_counter()

        # ---------------- Phase 1: Prefill ----------------
        t_prefill = time.perf_counter()
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)  # [1, L]
        prompt_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        logits = self.model(prompt_tensor, prompt_pos, kv_cache=kv_cache, last_only=True)  # [1, V]
        next_token = int(sample_next_token(logits, params, generator=generator).item())
        sync_device(self.device)
        per_step_ms.append((time.perf_counter() - t_prefill) * 1000.0)

        generated.append(next_token)
        if (
            not params.ignore_eos
            and self.config.eos_token_id is not None
            and next_token == self.config.eos_token_id
        ):
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return GenerationResult(
                output_ids=generated,
                prompt_len=len(prompt_ids),
                ttft_ms=per_step_ms[0],
                tpot_ms=0.0,
                total_ms=total_ms,
                per_step_ms=per_step_ms,
            )

        # ---------------- Phase 2: Decode ----------------
        for step in range(1, params.max_new_tokens):
            sync_device(self.device)
            t_step = time.perf_counter()

            cur_pos = len(prompt_ids) + step - 1
            input_ids = torch.tensor([[next_token]], dtype=torch.long, device=self.device)  # [1, 1]
            positions = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)  # [1, 1]
            logits = self.model(input_ids, positions, kv_cache=kv_cache, last_only=True)  # [1, V]
            next_token = int(sample_next_token(logits, params, generator=generator).item())

            sync_device(self.device)
            per_step_ms.append((time.perf_counter() - t_step) * 1000.0)

            generated.append(next_token)
            if (
                not params.ignore_eos
                and self.config.eos_token_id is not None
                and next_token == self.config.eos_token_id
            ):
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = per_step_ms[0]
        decode_steps = per_step_ms[1:]
        tpot_ms = sum(decode_steps) / len(decode_steps) if decode_steps else 0.0

        return GenerationResult(
            output_ids=generated,
            prompt_len=len(prompt_ids),
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_ms=total_ms,
            per_step_ms=per_step_ms,
        )
