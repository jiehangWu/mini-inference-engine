from __future__ import annotations

import pytest
import torch

from my_engine import (
    BaselineEngine,
    CausalLM,
    ModelConfig,
    SamplingParams,
    ServingEngine,
)


def test_continuous_batching_with_chunked_prefill_matches_m0_exact() -> None:
    """8 mixed-length requests under tight slot + token budgets match solo M0 token-for-token."""
    torch.manual_seed(123)
    cfg = ModelConfig.tiny(num_q_heads=8, num_kv_heads=2, qk_norm=True, eos_token_id=None)
    model = CausalLM(cfg).eval()
    baseline = BaselineEngine(model)

    workloads = [
        (torch.randint(10, 500, (5,)).tolist(), 12),
        (torch.randint(10, 500, (29,)).tolist(), 4),
        (torch.randint(10, 500, (11,)).tolist(), 8),
        (torch.randint(10, 500, (3,)).tolist(), 2),
        (torch.randint(10, 500, (24,)).tolist(), 6),
        (torch.randint(10, 500, (17,)).tolist(), 10),
        (torch.randint(10, 500, (7,)).tolist(), 1),
        (torch.randint(10, 500, (19,)).tolist(), 9),
    ]

    # Tight limits force both continuous slot recycling (3 slots for 8 reqs)
    # and multi-chunk prefills piggybacked with decodes (budget = 12 tokens/step).
    engine = ServingEngine(model, max_batch_size=3, max_seq_len=64, max_tokens_per_step=12)
    for prompt, max_new in workloads:
        engine.add_request(
            prompt, SamplingParams(temperature=0.0, max_new_tokens=max_new, ignore_eos=True)
        )

    completed, trace = engine.run_all()
    assert len(completed) == len(workloads)
    assert engine.kv_cache.num_active_slots == 0
    assert engine.kv_cache.num_free_slots == 3
    # Every step respected the token budget
    assert all(1 <= s.num_tokens <= 12 for s in trace)
    # At least one step actually mixed decode + prefill chunk in the same forward pass
    assert any(s.num_decode_tokens > 0 and s.num_prefill_tokens > 0 for s in trace)

    for req, (prompt, max_new) in zip(completed, workloads):
        expected = baseline.generate_with_cache(
            prompt, SamplingParams(temperature=0.0, max_new_tokens=max_new, ignore_eos=True)
        )
        assert req.output_ids == expected.output_ids
        assert req.ttft_ms is not None and req.ttft_ms > 0
        if max_new > 1:
            assert req.tpot_ms is not None and req.tpot_ms > 0


def test_decode_first_priority_and_chunk_piggybacking() -> None:
    """When a long prompt arrives mid-decode, decodes still advance every step while prefill chunks ride along."""
    torch.manual_seed(7)
    cfg = ModelConfig.tiny(eos_token_id=None)
    model = CausalLM(cfg).eval()
    engine = ServingEngine(model, max_batch_size=4, max_seq_len=64, max_tokens_per_step=8)

    # Admit 2 short prompts (3 tokens each) -> both finish prefill in step 0 (6 <= 8)
    r0 = engine.add_request([1, 2, 3], SamplingParams(max_new_tokens=6, ignore_eos=True))
    r1 = engine.add_request([4, 5, 6], SamplingParams(max_new_tokens=6, ignore_eos=True))
    s0 = engine.step()
    assert s0.num_prefill_tokens == 6
    assert s0.num_decode_tokens == 0
    assert s0.num_sampled == 2
    assert r0.is_decode and r1.is_decode

    # Now a 14-token prompt arrives while r0 and r1 are decoding!
    r2 = engine.add_request(list(range(10, 24)), SamplingParams(max_new_tokens=3, ignore_eos=True))

    # Step 1: r0 & r1 take 2 decode tokens, r2 gets remaining 6 prefill chunk tokens -> only 2 sampled
    s1 = engine.step()
    assert s1.num_decode_tokens == 2
    assert s1.num_prefill_tokens == 6
    assert s1.num_tokens == 8
    assert s1.num_sampled == 2
    assert r2.num_computed_tokens == 6 and r2.is_prefill and len(r2.output_ids) == 0

    # Step 2: r0 & r1 take 2 decode tokens, r2 gets next 6 prefill chunk tokens (12/14) -> still 2 sampled
    s2 = engine.step()
    assert s2.num_decode_tokens == 2
    assert s2.num_prefill_tokens == 6
    assert s2.num_sampled == 2
    assert r2.num_computed_tokens == 12 and r2.is_prefill

    # Step 3: r0 & r1 take 2 decode tokens, r2 finishes its final 2 tokens (14/14) -> ALL 3 sampled!
    s3 = engine.step()
    assert s3.num_decode_tokens == 2
    assert s3.num_prefill_tokens == 2
    assert s3.num_tokens == 4
    assert s3.num_sampled == 3
    assert r2.is_decode and len(r2.output_ids) == 1


def test_immediate_eviction_admits_waiting_request_next_step() -> None:
    """With 2 slots, a waiting request enters immediately when a short request finishes."""
    torch.manual_seed(9)
    cfg = ModelConfig.tiny(eos_token_id=None)
    model = CausalLM(cfg).eval()
    engine = ServingEngine(model, max_batch_size=2, max_seq_len=64, max_tokens_per_step=32)

    r_short = engine.add_request([1, 2, 3], SamplingParams(max_new_tokens=1, ignore_eos=True))
    r_long = engine.add_request([4, 5, 6], SamplingParams(max_new_tokens=5, ignore_eos=True))
    r_wait = engine.add_request([7, 8, 9, 10], SamplingParams(max_new_tokens=2, ignore_eos=True))

    # Step 0: r_short & r_long fill both slots; r_short finishes after 1 token and frees its slot immediately
    s0 = engine.step()
    assert s0.finished_req_ids == [r_short.req_id]
    assert r_short.finished and r_short.slot_idx == -1
    assert not r_long.finished
    assert len(engine.scheduler.waiting) == 1
    assert engine.kv_cache.num_free_slots == 1

    # Step 1: r_wait is immediately admitted into the freed slot while r_long is still decoding!
    s1 = engine.step()
    assert r_wait.slot_idx >= 0
    assert s1.num_decode_tokens == 1
    assert s1.num_prefill_tokens == 4
    assert len(engine.scheduler.waiting) == 0


def test_mixed_sampling_params_and_overflow_rejection() -> None:
    torch.manual_seed(21)
    cfg = ModelConfig.tiny(eos_token_id=None)
    model = CausalLM(cfg).eval()
    engine = ServingEngine(model, max_batch_size=2, max_seq_len=16, max_tokens_per_step=16)

    with pytest.raises(ValueError, match="exceeding kv_cache.max_seq_len"):
        engine.add_request([1] * 10, SamplingParams(max_new_tokens=10))

    r_greedy = engine.add_request([1, 2, 3], SamplingParams(temperature=0.0, max_new_tokens=4, ignore_eos=True))
    r_stoch = engine.add_request([4, 5, 6], SamplingParams(temperature=0.8, top_k=10, max_new_tokens=4, ignore_eos=True))

    gen = torch.Generator().manual_seed(0)
    completed, _ = engine.run_all(generator=gen)
    assert len(completed) == 2

    baseline = BaselineEngine(model)
    expected_greedy = baseline.generate_with_cache(
        [1, 2, 3], SamplingParams(temperature=0.0, max_new_tokens=4, ignore_eos=True)
    )
    assert r_greedy.output_ids == expected_greedy.output_ids
    assert len(r_stoch.output_ids) == 4
