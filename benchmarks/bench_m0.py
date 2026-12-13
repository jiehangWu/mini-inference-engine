"""Milestone 0 Benchmark: No-KV-Cache vs. Naive KV Cache.

Run locally on Mac CPU/MPS:
    uv run python benchmarks/bench_m0.py
    uv run python benchmarks/bench_m0.py --device mps
    uv run python benchmarks/bench_m0.py --model Qwen/Qwen2.5-0.5B-Instruct --device mps
"""

from __future__ import annotations

import argparse

import torch

from my_engine import BaselineEngine, CausalLM, ModelConfig, SamplingParams


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="M0 Baseline Benchmark: No-Cache vs. Naive KV Cache")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--model", default=None, help="Optional HF model ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--decode-steps", type=int, default=64)
    args = parser.parse_args()

    device = pick_device(args.device)
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32

    if args.model:
        print(f"Loading HF model '{args.model}' on {device} ({dtype})...")
        model = CausalLM.from_hf_pretrained(args.model, device=device, dtype=dtype)
    else:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=32000,
            hidden_size=512,
            intermediate_size=1376,
            num_layers=8,
            num_q_heads=8,
            num_kv_heads=2,
            head_dim=64,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
            eos_token_id=None,
        )
        print(
            f"Using synthetic GQA model (L={cfg.num_layers}, H={cfg.hidden_size}, "
            f"n_q={cfg.num_q_heads}, n_kv={cfg.num_kv_heads}, V={cfg.vocab_size}) "
            f"on {device} ({dtype})"
        )
        model = CausalLM(cfg).to(device=device, dtype=dtype)

    engine = BaselineEngine(model)
    params = SamplingParams(temperature=0.0, max_new_tokens=args.decode_steps, ignore_eos=True)

    # Warmup (especially important on MPS/CUDA for kernel compilation)
    _ = engine.generate_with_cache([1, 2, 3, 4], SamplingParams(max_new_tokens=4, ignore_eos=True))

    print(
        f"\n{'Prompt':>6} | {'Mode':<10} | {'TTFT (ms)':>9} | {'TPOT (ms)':>9} | "
        f"{'Step 1->N (ms)':>16} | {'Decode tok/s':>12} | {'Total (ms)':>10} | {'Speedup':>7} | Match"
    )
    print("-" * 106)

    for prompt_len in args.prompt_lens:
        prompt_ids = torch.randint(10, min(1000, model.config.vocab_size), (prompt_len,)).tolist()

        res_no = engine.generate_no_cache(prompt_ids, params)
        res_kv = engine.generate_with_cache(prompt_ids, params)
        exact = res_no.output_ids == res_kv.output_ids
        speedup = res_no.total_ms / res_kv.total_ms if res_kv.total_ms > 0 else 0.0

        def step_span(steps: list[float]) -> str:
            if len(steps) < 2:
                return "-"
            return f"{steps[1]:.1f} -> {steps[-1]:.1f}"

        print(
            f"{prompt_len:>6} | {'no_cache':<10} | {res_no.ttft_ms:>9.2f} | {res_no.tpot_ms:>9.2f} | "
            f"{step_span(res_no.per_step_ms):>16} | {res_no.decode_tokens_per_sec:>12.1f} | "
            f"{res_no.total_ms:>10.1f} | {'1.00x':>7} | -"
        )
        print(
            f"{prompt_len:>6} | {'kv_cache':<10} | {res_kv.ttft_ms:>9.2f} | {res_kv.tpot_ms:>9.2f} | "
            f"{step_span(res_kv.per_step_ms):>16} | {res_kv.decode_tokens_per_sec:>12.1f} | "
            f"{res_kv.total_ms:>10.1f} | {speedup:>6.2f}x | {'OK' if exact else 'DIFF'}"
        )


if __name__ == "__main__":
    main()
