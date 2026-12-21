from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .core import BatchMetadata, Request
from .kv_cache import SlotKVCache


@dataclass(frozen=True)
class SchedulerConfig:
    """Knobs controlling continuous batching and chunked prefill."""

    max_batch_size: int = 16
    max_tokens_per_step: int = 256  # Token budget per forward pass (Sarathi-Serve style)

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        if self.max_tokens_per_step <= 0:
            raise ValueError("max_tokens_per_step must be positive")


class Scheduler:
    """Milestone 1 iteration-level scheduler with continuous batching + chunked prefill.

    Each step follows a 3-pass priority policy within `max_tokens_per_step`:
      1. Running decode requests (1 token each) -> keeps streaming TPOT smooth.
      2. Running in-progress chunked prefills   -> finishes already-admitted prompts first.
      3. Waiting requests (admitted if a KV slot & token budget remain) -> sliced to fit budget.

    After each forward pass, finished requests immediately release their KV slots so
    waiting requests can join on the very next iteration (no static-batch head-of-line wait).
    """

    def __init__(self, kv_cache: SlotKVCache, config: SchedulerConfig) -> None:
        if config.max_batch_size > kv_cache.max_batch_size:
            raise ValueError(
                f"SchedulerConfig.max_batch_size ({config.max_batch_size}) exceeds "
                f"kv_cache.max_batch_size ({kv_cache.max_batch_size})"
            )
        self.kv_cache = kv_cache
        self.config = config
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.completed: list[Request] = []

    def add_request(self, req: Request) -> None:
        max_needed = req.prompt_len + req.sampling_params.max_new_tokens
        if max_needed > self.kv_cache.max_seq_len:
            raise ValueError(
                f"Request {req.req_id} needs up to {max_needed} tokens, "
                f"exceeding kv_cache.max_seq_len={self.kv_cache.max_seq_len}"
            )
        self.waiting.append(req)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> list[tuple[Request, int]]:
        """Select (request, num_tokens) pairs for the next ragged forward pass."""
        budget = self.config.max_tokens_per_step
        scheduled: list[tuple[Request, int]] = []

        # Pass 1: Ongoing decodes get 1 token each so streaming latency stays low
        for req in self.running:
            if budget <= 0:
                break
            if req.is_decode:
                scheduled.append((req, 1))
                budget -= 1

        # Pass 2: Running chunked prefills continue with remaining budget
        for req in self.running:
            if budget <= 0:
                break
            if req.is_prefill:
                n_tok = min(req.num_uncomputed, budget)
                if n_tok > 0:
                    scheduled.append((req, n_tok))
                    budget -= n_tok

        # Pass 3: Admit new waiting requests while both KV slots and token budget remain
        while (
            budget > 0
            and self.waiting
            and len(self.running) < self.config.max_batch_size
            and self.kv_cache.num_free_slots > 0
        ):
            req = self.waiting.popleft()
            req.slot_idx = self.kv_cache.allocate_slot()
            self.running.append(req)

            n_tok = min(req.num_uncomputed, budget)
            scheduled.append((req, n_tok))
            budget -= n_tok

        return scheduled

    def post_step(
        self,
        meta: BatchMetadata,
        sampled_tokens: list[int],
        *,
        eos_token_id: int | None,
        now: float,
    ) -> list[Request]:
        """Commit KV progress, append sampled tokens, and immediately evict finished requests."""
        if len(sampled_tokens) != len(meta.sample_reqs):
            raise ValueError(
                f"Expected {len(meta.sample_reqs)} sampled tokens, got {len(sampled_tokens)}"
            )

        # 1. Advance num_computed_tokens for every request that ran in this forward pass
        for req, q_len in zip(meta.reqs, meta.q_lens):
            req.commit_computed(q_len)

        # 2. Record sampled tokens ONLY for requests that completed prefill or decoded
        for req, tok_id in zip(meta.sample_reqs, sampled_tokens):
            if req.first_token_time is None:
                req.first_token_time = now
            req.token_times.append(now)
            req.append_output(tok_id, eos_token_id=eos_token_id)

        # 3. Continuous batching eviction: free slots immediately on the same step
        still_running: list[Request] = []
        finished_now: list[Request] = []
        for req in self.running:
            if req.finished:
                req.finish_time = now
                self.kv_cache.free_slot(req.slot_idx)
                req.slot_idx = -1
                finished_now.append(req)
                self.completed.append(req)
            else:
                still_running.append(req)

        self.running = still_running
        return finished_now
