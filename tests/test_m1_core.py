from __future__ import annotations

import pytest

from my_engine.config import SamplingParams
from my_engine.core import RaggedBatch, Request


def test_request_chunked_prefill_to_decode_lifecycle() -> None:
    req = Request(
        req_id=0,
        prompt_ids=[10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        sampling_params=SamplingParams(max_new_tokens=2),
        slot_idx=0,
    )
    assert req.is_prefill and not req.is_decode

    # Chunk 1: [0..4), not finished prefill -> will_sample=False
    toks, pos, will_sample = req.peek_next_chunk(4)
    assert toks == [10, 11, 12, 13]
    assert pos == [0, 1, 2, 3]
    assert will_sample is False
    req.commit_computed(4)
    assert req.is_prefill

    # Chunk 2: [4..8), still prefilling -> will_sample=False
    toks, pos, will_sample = req.peek_next_chunk(4)
    assert toks == [14, 15, 16, 17]
    assert pos == [4, 5, 6, 7]
    assert will_sample is False
    req.commit_computed(4)

    # Chunk 3: [8..10), reaches end of prompt -> will_sample=True
    toks, pos, will_sample = req.peek_next_chunk(4)
    assert toks == [18, 19]
    assert pos == [8, 9]
    assert will_sample is True
    req.commit_computed(2)
    req.append_output(99, eos_token_id=2)
    assert req.is_decode and not req.finished

    # Decode step 1: feeds only the newly generated token at pos 10
    toks, pos, will_sample = req.peek_next_chunk(4)
    assert toks == [99]
    assert pos == [10]
    assert will_sample is True
    req.commit_computed(1)
    req.append_output(100, eos_token_id=2)
    assert req.finished
    assert req.output_ids == [99, 100]


def test_ragged_batch_packs_mixed_prefill_and_decode_without_padding() -> None:
    # Req 0: fresh 7-token prompt, only gets a 4-token chunk this step -> no sample
    r0 = Request(req_id=0, prompt_ids=[1, 2, 3, 4, 5, 6, 7], sampling_params=SamplingParams(), slot_idx=0)

    # Req 1: 7-token prompt with 4 tokens already cached -> finishes final 3 tokens -> samples!
    r1 = Request(
        req_id=1,
        prompt_ids=[10, 20, 30, 40, 50, 60, 70],
        sampling_params=SamplingParams(),
        num_computed_tokens=4,
        slot_idx=2,
    )

    # Req 2: already in decode at position 3 (3 prompt + 1 output token, 3 computed) -> 1 token -> samples!
    r2 = Request(
        req_id=2,
        prompt_ids=[100, 101, 102],
        sampling_params=SamplingParams(),
        output_ids=[200],
        num_computed_tokens=3,
        slot_idx=1,
    )

    batch = RaggedBatch.build([(r0, 4), (r1, 4), (r2, 1)])

    assert batch.num_tokens == 8  # 4 + 3 + 1 = 8, ZERO padding tokens!
    assert batch.input_ids.tolist() == [1, 2, 3, 4, 50, 60, 70, 200]
    assert batch.positions.tolist() == [0, 1, 2, 3, 4, 5, 6, 3]

    meta = batch.metadata
    assert meta.slot_ids == [0, 2, 1]
    assert meta.q_lens == [4, 3, 1]
    assert meta.past_lens == [0, 4, 3]
    assert meta.cu_seqlens_q == [0, 4, 7, 8]
    assert meta.will_sample == [False, True, True]
    assert meta.sample_token_indices == [6, 7]
    assert [r.req_id for r in meta.sample_reqs] == [1, 2]


def test_ragged_batch_rejects_unassigned_slot() -> None:
    r = Request(req_id=0, prompt_ids=[1, 2], sampling_params=SamplingParams())
    with pytest.raises(ValueError, match="slot_idx"):
        RaggedBatch.build([(r, 2)])
