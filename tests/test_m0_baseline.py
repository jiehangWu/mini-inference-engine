from __future__ import annotations

import pytest
import torch

from my_engine import BaselineEngine, CausalLM, ModelConfig, NaiveKVCache, SamplingParams
from my_engine.sampler import sample_next_token


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,qk_norm,attention_bias,tie_word_embeddings",
    [
        (8, 2, False, False, True),   # Llama-3 style GQA
        (8, 1, False, False, True),   # MQA
        (4, 4, False, True, True),    # Qwen2 style MHA + QKV bias
        (8, 2, True, False, False),   # Qwen3 style GQA + QK-Norm + untied lm_head
    ],
)
def test_kv_cache_matches_no_cache_greedy(
    num_q_heads: int,
    num_kv_heads: int,
    qk_norm: bool,
    attention_bias: bool,
    tie_word_embeddings: bool,
) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.tiny(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        qk_norm=qk_norm,
        attention_bias=attention_bias,
        tie_word_embeddings=tie_word_embeddings,
        eos_token_id=None,
    )
    model = CausalLM(cfg)
    engine = BaselineEngine(model)

    prompt = [5, 17, 42, 99, 12, 7, 301]
    params = SamplingParams(temperature=0.0, max_new_tokens=16, ignore_eos=True)

    res_no_cache = engine.generate_no_cache(prompt, params)
    res_cached = engine.generate_with_cache(prompt, params)

    assert res_cached.output_ids == res_no_cache.output_ids
    assert res_cached.num_generated == 16


def test_step_by_step_logits_match_full_forward() -> None:
    """Verify numerical equivalence of cached 1-token decode vs. full uncached forward."""
    torch.manual_seed(42)
    cfg = ModelConfig.tiny(num_q_heads=8, num_kv_heads=2, qk_norm=True)
    model = CausalLM(cfg)
    model.eval()

    tokens = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.long)
    full_pos = torch.arange(tokens.shape[1], dtype=torch.long).unsqueeze(0)
    full_logits = model(tokens, full_pos, kv_cache=None, last_only=False)  # [1, 8, V]

    cache = NaiveKVCache(cfg, batch_size=1, max_seq_len=16)
    # Prefill first 4 tokens, then decode remaining 4 tokens one by one
    prefill_logits = model(tokens[:, :4], full_pos[:, :4], kv_cache=cache, last_only=False)
    torch.testing.assert_close(prefill_logits, full_logits[:, :4], atol=1e-5, rtol=1e-4)

    for pos in range(4, 8):
        step_logits = model(
            tokens[:, pos : pos + 1],
            full_pos[:, pos : pos + 1],
            kv_cache=cache,
            last_only=True,
        )
        torch.testing.assert_close(step_logits, full_logits[:, pos], atol=1e-5, rtol=1e-4)


def test_chunked_prefill_causal_mask_matches_single_prefill() -> None:
    """Prefilling [0..4) then [4..10) with KV cache must match prefilling [0..10) at once."""
    torch.manual_seed(7)
    cfg = ModelConfig.tiny(num_q_heads=8, num_kv_heads=2)
    model = CausalLM(cfg)
    model.eval()

    tokens = torch.randint(0, cfg.vocab_size, (1, 10))
    positions = torch.arange(10).unsqueeze(0)

    expected = model(tokens, positions, kv_cache=None, last_only=False)

    cache = NaiveKVCache(cfg, batch_size=1, max_seq_len=16)
    out_chunk1 = model(tokens[:, :4], positions[:, :4], kv_cache=cache, last_only=False)
    out_chunk2 = model(tokens[:, 4:], positions[:, 4:], kv_cache=cache, last_only=False)
    combined = torch.cat([out_chunk1, out_chunk2], dim=1)

    assert cache.seq_len == 10
    torch.testing.assert_close(combined, expected, atol=1e-5, rtol=1e-4)


def test_kv_cache_overflow_and_utilization() -> None:
    cfg = ModelConfig.tiny(num_layers=2, num_kv_heads=2, head_dim=16)
    cache = NaiveKVCache(cfg, batch_size=1, max_seq_len=8)
    assert cache.utilization == 0.0

    k = torch.zeros(1, 2, 5, 16)
    v = torch.zeros(1, 2, 5, 16)
    for layer_id in range(cfg.num_layers):
        k_full, v_full = cache.update(layer_id, k, v)
        assert k_full.shape == (1, 2, 5, 16)
        assert v_full.shape == (1, 2, 5, 16)
    assert cache.seq_len == 5
    assert cache.utilization == pytest.approx(5 / 8)

    with pytest.raises(ValueError, match="KV cache overflow"):
        cache.update(0, torch.zeros(1, 2, 4, 16), torch.zeros(1, 2, 4, 16))


def test_sampler_top_k_and_top_p() -> None:
    logits = torch.tensor([[10.0, 9.0, -100.0, -100.0, -100.0]])
    gen = torch.Generator().manual_seed(123)

    # top_k=2 must only ever sample from {0, 1}
    params_k = SamplingParams(temperature=1.0, top_k=2)
    samples = {int(sample_next_token(logits, params_k, generator=gen).item()) for _ in range(30)}
    assert samples.issubset({0, 1})

    # top_p=0.5 when token 0 has ~73% prob must deterministically pick token 0
    params_p = SamplingParams(temperature=1.0, top_p=0.5)
    for _ in range(10):
        assert int(sample_next_token(logits, params_p, generator=gen).item()) == 0


def test_parity_with_hf_qwen2_and_qwen3() -> None:
    """Offline mathematical parity test against Hugging Face's Qwen2 and Qwen3 models."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

    for hf_cls, hf_cfg in [
        (
            Qwen2ForCausalLM,
            Qwen2Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=128,
                tie_word_embeddings=True,
            ),
        ),
        (
            Qwen3ForCausalLM,
            Qwen3Config(
                vocab_size=256,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                max_position_embeddings=128,
                tie_word_embeddings=True,
            ),
        ),
    ]:
        torch.manual_seed(99)
        hf_model = hf_cls(hf_cfg).eval()
        my_cfg = ModelConfig.from_hf_config(hf_cfg)
        my_model = CausalLM(my_cfg).eval()

        # Copy weights from HF model into our raw-PyTorch CausalLM
        mapped = {
            (k[len("model.") :] if k.startswith("model.") else k): v
            for k, v in hf_model.state_dict().items()
        }
        if my_cfg.tie_word_embeddings and "lm_head.weight" not in mapped:
            mapped["lm_head.weight"] = mapped["embed_tokens.weight"]
        my_model.load_state_dict(mapped, strict=False)

        input_ids = torch.randint(0, 256, (1, 12))
        positions = torch.arange(12).unsqueeze(0)

        with torch.inference_mode():
            hf_logits = hf_model(input_ids=input_ids).logits
            my_logits = my_model(input_ids, positions, kv_cache=None, last_only=False)

        torch.testing.assert_close(my_logits, hf_logits, atol=1e-4, rtol=1e-4)
