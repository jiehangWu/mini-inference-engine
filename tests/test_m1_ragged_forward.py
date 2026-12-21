from __future__ import annotations

import pytest
import torch

from my_engine import (
    BaselineEngine,
    CausalLM,
    ModelConfig,
    RaggedBatch,
    Request,
    SamplingParams,
    SlotKVCache,
)


def _solo_last_logits(model: CausalLM, tokens: list[int]) -> torch.Tensor:
    ids = torch.tensor([tokens], dtype=torch.long)
    pos = torch.arange(len(tokens), dtype=torch.long).unsqueeze(0)
    return model(ids, pos, kv_cache=None, last_only=True).squeeze(0)  # [V]


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,qk_norm,attention_bias",
    [
        (8, 2, False, False),  # Llama-3 style GQA
        (8, 1, False, False),  # MQA
        (4, 4, False, True),   # Qwen2 style MHA + QKV bias
        (8, 2, True, False),   # Qwen3 style GQA + QK-Norm
    ],
)
def test_mixed_prefill_chunk_and_decode_matches_solo_m0(
    num_q_heads: int,
    num_kv_heads: int,
    qk_norm: bool,
    attention_bias: bool,
) -> None:
    """One ragged pass mixing fresh chunk, final chunk, and decode must match solo M0 logits."""
    torch.manual_seed(11)
    cfg = ModelConfig.tiny(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        qk_norm=qk_norm,
        attention_bias=attention_bias,
        eos_token_id=None,
    )
    model = CausalLM(cfg).eval()
    kv_cache = SlotKVCache(cfg, max_batch_size=4, max_seq_len=32)

    p0 = [5, 12, 33, 44, 55, 66, 77]       # 7 tokens -> will run in 2 chunks (4 + 3)
    p1 = [8, 19, 21, 90, 91, 92]           # 6 tokens -> chunk 1 (3) first, then chunk 2 (3)
    p2 = [100, 101, 102, 103]              # 4 tokens -> full prefill, then decode 1 token

    r0 = Request(0, p0, SamplingParams(max_new_tokens=4), slot_idx=kv_cache.allocate_slot())
    r1 = Request(1, p1, SamplingParams(max_new_tokens=4), slot_idx=kv_cache.allocate_slot())
    r2 = Request(2, p2, SamplingParams(max_new_tokens=4), slot_idx=kv_cache.allocate_slot())

    # Step 1: r1 runs its first chunk (3 of 6 -> no sample), r2 runs full prefill (4 of 4 -> sample)
    batch1 = RaggedBatch.build([(r1, 3), (r2, 4)])
    logits1 = model.forward_ragged(batch1, kv_cache)
    assert logits1.shape == (1, cfg.vocab_size)  # Only r2 sampled
    torch.testing.assert_close(logits1[0], _solo_last_logits(model, p2), atol=1e-5, rtol=1e-4)

    r1.commit_computed(3)
    r2.commit_computed(4)
    tok_r2 = int(torch.argmax(logits1[0]).item())
    r2.append_output(tok_r2)

    # Step 2 (the real mixed batch!):
    #   r0: fresh chunk 1 (4 of 7 -> no sample)
    #   r1: final chunk 2 (3 of 6 -> sample!)
    #   r2: decode step   (1 token -> sample!)
    batch2 = RaggedBatch.build([(r0, 4), (r1, 4), (r2, 1)])
    assert batch2.num_tokens == 8  # 4 + 3 + 1
    logits2 = model.forward_ragged(batch2, kv_cache)
    assert logits2.shape == (2, cfg.vocab_size)

    torch.testing.assert_close(logits2[0], _solo_last_logits(model, p1), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        logits2[1], _solo_last_logits(model, p2 + [tok_r2]), atol=1e-5, rtol=1e-4
    )

    r0.commit_computed(4)
    r1.commit_computed(3)
    r2.commit_computed(1)

    # Step 3: finish r0's second chunk (3 of 7 -> sample!)
    batch3 = RaggedBatch.build([(r0, 4)])
    logits3 = model.forward_ragged(batch3, kv_cache)
    assert logits3.shape == (1, cfg.vocab_size)
    torch.testing.assert_close(logits3[0], _solo_last_logits(model, p0), atol=1e-5, rtol=1e-4)


def test_all_chunked_step_skips_lm_head() -> None:
    """When no request finishes prefill in a step, forward_ragged returns [0, V] cleanly."""
    torch.manual_seed(3)
    cfg = ModelConfig.tiny(eos_token_id=None)
    model = CausalLM(cfg).eval()
    kv_cache = SlotKVCache(cfg, max_batch_size=2, max_seq_len=32)

    r0 = Request(0, [1, 2, 3, 4, 5, 6], SamplingParams(), slot_idx=kv_cache.allocate_slot())
    r1 = Request(1, [7, 8, 9, 10, 11], SamplingParams(), slot_idx=kv_cache.allocate_slot())

    batch = RaggedBatch.build([(r0, 3), (r1, 2)])
    logits = model.forward_ragged(batch, kv_cache)
    assert logits.shape == (0, cfg.vocab_size)

    r0.commit_computed(3)
    r1.commit_computed(2)

    # Finish both prompts and confirm KV from the zero-sample step was written accurately
    batch2 = RaggedBatch.build([(r0, 10), (r1, 10)])
    logits2 = model.forward_ragged(batch2, kv_cache)
    assert logits2.shape == (2, cfg.vocab_size)
    torch.testing.assert_close(logits2[0], _solo_last_logits(model, r0.prompt_ids), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(logits2[1], _solo_last_logits(model, r1.prompt_ids), atol=1e-5, rtol=1e-4)


def test_slot_reuse_has_no_cross_contamination() -> None:
    """Freeing a slot and immediately reassigning it to a new request matches solo M0."""
    torch.manual_seed(5)
    cfg = ModelConfig.tiny(eos_token_id=None)
    model = CausalLM(cfg).eval()
    baseline = BaselineEngine(model)
    kv_cache = SlotKVCache(cfg, max_batch_size=1, max_seq_len=32)

    # First request occupies slot 0 with a long prompt
    slot = kv_cache.allocate_slot()
    assert slot == 0 and kv_cache.num_free_slots == 0
    r_old = Request(0, [10, 20, 30, 40, 50, 60, 70, 80], SamplingParams(max_new_tokens=3), slot_idx=slot)
    model.forward_ragged(RaggedBatch.build([(r_old, 8)]), kv_cache)
    kv_cache.free_slot(slot)
    assert kv_cache.num_free_slots == 1

    # Brand new shorter request reuses slot 0
    slot2 = kv_cache.allocate_slot()
    assert slot2 == 0
    prompt_new = [3, 4, 5]
    r_new = Request(1, prompt_new, SamplingParams(max_new_tokens=6, ignore_eos=True), slot_idx=slot2)
    for _ in range(6):
        batch = RaggedBatch.build([(r_new, 16)])
        logits = model.forward_ragged(batch, kv_cache)
        r_new.commit_computed(batch.metadata.q_lens[0])
        r_new.append_output(int(torch.argmax(logits[0]).item()))

    expected = baseline.generate_with_cache(
        prompt_new, SamplingParams(max_new_tokens=6, ignore_eos=True)
    )
    assert r_new.output_ids == expected.output_ids
