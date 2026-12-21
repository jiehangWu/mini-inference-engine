from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import SamplingParams


@dataclass
class Request:
    """Lifecycle state of one user generation request.

    Key invariant (unifies prefill, chunked prefill, decode, and later prefix caching):
        all_tokens = prompt_ids + output_ids   (length = total_len)
        [0 .. num_computed_tokens)             -> KV already computed and stored in cache
        [num_computed_tokens .. total_len)     -> tokens still waiting to be fed into model

    Lifecycle example (prompt_len = 10, chunk_size = 4):
        1. Start:        num_computed_tokens = 0,  total_len = 10 -> chunk [0..4),  will_sample=False
        2. After chunk1: num_computed_tokens = 4,  total_len = 10 -> chunk [4..8),  will_sample=False
        3. After chunk2: num_computed_tokens = 8,  total_len = 10 -> chunk [8..10), will_sample=True -> sample tok0
        4. Decode step1: num_computed_tokens = 10, total_len = 11 -> token [10..11), will_sample=True -> sample tok1
    """

    req_id: int
    prompt_ids: list[int]
    sampling_params: SamplingParams
    output_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    slot_idx: int = -1
    finished: bool = False

    # Timing hooks for serving metrics (filled by ServingEngine)
    arrival_time: float | None = None
    first_token_time: float | None = None
    finish_time: float | None = None
    token_times: list[float] = field(default_factory=list)

    @property
    def ttft_ms(self) -> float | None:
        if self.arrival_time is None or self.first_token_time is None:
            return None
        return (self.first_token_time - self.arrival_time) * 1000.0

    @property
    def itl_ms(self) -> list[float]:
        """Per-token inter-token latencies (ms) between consecutive output tokens."""
        return [
            (self.token_times[i] - self.token_times[i - 1]) * 1000.0
            for i in range(1, len(self.token_times))
        ]

    @property
    def tpot_ms(self) -> float | None:
        itls = self.itl_ms
        if not itls:
            return None
        return sum(itls) / len(itls)

    def __post_init__(self) -> None:
        if not self.prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        if not (0 <= self.num_computed_tokens <= len(self.prompt_ids)):
            raise ValueError(
                f"num_computed_tokens ({self.num_computed_tokens}) must be in "
                f"[0, {len(self.prompt_ids)}]"
            )

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_ids)

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_uncomputed(self) -> int:
        return self.total_len - self.num_computed_tokens

    @property
    def is_prefill(self) -> bool:
        return self.num_computed_tokens < self.prompt_len

    @property
    def is_decode(self) -> bool:
        return not self.is_prefill and not self.finished

    def token_at(self, pos: int) -> int:
        if pos < len(self.prompt_ids):
            return self.prompt_ids[pos]
        return self.output_ids[pos - len(self.prompt_ids)]

    def peek_next_chunk(self, max_tokens: int) -> tuple[list[int], list[int], bool]:
        """Return (token_ids, positions, will_sample) for the next step without mutating state."""
        if self.finished:
            raise RuntimeError(f"Request {self.req_id} is already finished")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        start = self.num_computed_tokens
        n = min(self.num_uncomputed, max_tokens)
        if n <= 0:
            raise RuntimeError(f"Request {self.req_id} has no uncomputed tokens to schedule")

        end = start + n
        tokens = [self.token_at(p) for p in range(start, end)]
        positions = list(range(start, end))
        # Only sample a next token when we have processed through the end of the prompt/sequence
        will_sample = end == self.total_len
        return tokens, positions, will_sample

    def commit_computed(self, num_tokens: int) -> None:
        """Advance num_computed_tokens after the model forward pass writes their KV entries."""
        self.num_computed_tokens += num_tokens
        if self.num_computed_tokens > self.total_len:
            raise RuntimeError(
                f"Request {self.req_id}: num_computed_tokens ({self.num_computed_tokens}) "
                f"exceeded total_len ({self.total_len})"
            )

    def append_output(self, token_id: int, eos_token_id: int | None = None) -> None:
        """Record a newly sampled token and check stopping conditions."""
        self.output_ids.append(token_id)
        hit_max = len(self.output_ids) >= self.sampling_params.max_new_tokens
        hit_eos = (
            not self.sampling_params.ignore_eos
            and eos_token_id is not None
            and token_id == eos_token_id
        )
        if hit_max or hit_eos:
            self.finished = True


@dataclass(frozen=True)
class BatchMetadata:
    """CSR-style boundary metadata describing a flat 1-D ragged batch of mixed requests.

    Example with 3 requests packed into 1 flat tensor of 8 tokens:
        Req 0 (prefill chunk 1): q_len=4, past_len=0,  will_sample=False -> rows [0..4)
        Req 1 (prefill chunk 2): q_len=3, past_len=4,  will_sample=True  -> rows [4..7), sample row 6
        Req 2 (decode step):     q_len=1, past_len=10, will_sample=True  -> rows [7..8), sample row 7

        cu_seqlens_q         = [0, 4, 7, 8]
        sample_token_indices = [6, 7]
        sample_reqs          = [Req 1, Req 2]
    """

    reqs: list[Request]
    slot_ids: list[int]
    q_lens: list[int]
    past_lens: list[int]
    will_sample: list[bool]
    cu_seqlens_q: list[int]
    sample_token_indices: list[int]
    sample_reqs: list[Request]

    @property
    def num_reqs(self) -> int:
        return len(self.reqs)

    @property
    def total_tokens(self) -> int:
        return self.cu_seqlens_q[-1]


@dataclass(frozen=True)
class RaggedBatch:
    """Flat 1-D input tensors + boundary metadata fed into one ragged forward pass."""

    input_ids: torch.Tensor  # [N_tokens] int64
    positions: torch.Tensor  # [N_tokens] int64
    metadata: BatchMetadata

    @property
    def num_tokens(self) -> int:
        return int(self.input_ids.shape[0])

    @classmethod
    def build(
        cls,
        scheduled: list[tuple[Request, int]],
        *,
        device: str | torch.device = "cpu",
    ) -> RaggedBatch:
        """Pack a list of (request, num_tokens) pairs into a flat 1-D RaggedBatch."""
        if not scheduled:
            raise ValueError("Cannot build RaggedBatch from an empty schedule")

        flat_ids: list[int] = []
        flat_pos: list[int] = []
        reqs: list[Request] = []
        slot_ids: list[int] = []
        q_lens: list[int] = []
        past_lens: list[int] = []
        will_sample_flags: list[bool] = []
        cu_seqlens_q: list[int] = [0]
        sample_token_indices: list[int] = []
        sample_reqs: list[Request] = []

        cursor = 0
        for req, n_tok in scheduled:
            if req.slot_idx < 0:
                raise ValueError(f"Request {req.req_id} has no assigned KV slot_idx")
            toks, pos, will_sample = req.peek_next_chunk(n_tok)
            actual_n = len(toks)

            flat_ids.extend(toks)
            flat_pos.extend(pos)
            reqs.append(req)
            slot_ids.append(req.slot_idx)
            q_lens.append(actual_n)
            past_lens.append(req.num_computed_tokens)
            will_sample_flags.append(will_sample)

            cursor += actual_n
            cu_seqlens_q.append(cursor)
            if will_sample:
                sample_token_indices.append(cursor - 1)
                sample_reqs.append(req)

        meta = BatchMetadata(
            reqs=reqs,
            slot_ids=slot_ids,
            q_lens=q_lens,
            past_lens=past_lens,
            will_sample=will_sample_flags,
            cu_seqlens_q=cu_seqlens_q,
            sample_token_indices=sample_token_indices,
            sample_reqs=sample_reqs,
        )
        dev = torch.device(device)
        return cls(
            input_ids=torch.tensor(flat_ids, dtype=torch.long, device=dev),
            positions=torch.tensor(flat_pos, dtype=torch.long, device=dev),
            metadata=meta,
        )
