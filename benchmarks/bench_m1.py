"""Milestone 1 Benchmark: Sequential vs. Static Batching vs. Continuous Batching + Chunked Prefill.

Run locally on Mac CPU/MPS:
    uv run python benchmarks/bench_m1.py --device cpu
    uv run python benchmarks/bench_m1.py --device mps
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import torch

from my_engine import (
    BaselineEngine,
    CausalLM,
    ModelConfig,
    SamplingParams,
    ServingEngine,
)
from my_engine.engine import sync_device


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = min(len(xs) - 1, max(0, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[idx]


@dataclass
class BenchSummary:
    name: str
    total_ms: float
    total_out_tokens: int
    mean_ttft_ms: float
    mean_itl_ms: float
    p99_itl_ms: float
    max_itl_ms: float
    outputs: list[list[int]]

    @property
    def out_tok_per_sec(self) -> float:
        return self.total_out_tokens / (self.total_ms / 1000.0) if self.total_ms > 0 else 0.0


def run_sequential_m0(
    model: CausalLM, workloads: list[tuple[list[int], int]]
) -> BenchSummary:
    """M0 baseline: process requests strictly one at a time."""
    engine = BaselineEngine(model)
    device = engine.device

    sync_device(device)
    t_all = time.perf_counter()

    outputs: list[list[int]] = []
    ttfts: list[float] = []
    itls: list[float] = []

    for prompt, max_new in workloads:
        params = SamplingParams(temperature=0.0, max_new_tokens=max_new, ignore_eos=True)
        res = engine.generate_with_cache(prompt, params)
        outputs.append(res.output_ids)
        # In a queued sequential server, TTFT includes waiting behind earlier requests
        ttfts.append((time.perf_counter() - t_all) * 1000.0 - sum(res.per_step_ms[1:]))
        itls.extend(res.per_step_ms[1:])

    sync_device(device)
    total_ms = (time.perf_counter() - t_all) * 1000.0
    total_out = sum(len(o) for o in outputs)
    return BenchSummary(
        name="M0 Sequential (B=1)",
        total_ms=total_ms,
        total_out_tokens=total_out,
        mean_ttft_ms=sum(ttfts) / len(ttfts),
        mean_itl_ms=sum(itls) / len(itls) if itls else 0.0,
        p99_itl_ms=percentile(itls, 99),
        max_itl_ms=max(itls) if itls else 0.0,
        outputs=outputs,
    )


@torch.inference_mode()
def run_static_padding_batch(
    model: CausalLM,
    workloads: list[tuple[list[int], int]],
    *,
    batch_size: int,
) -> BenchSummary:
    """Naive static batching with right-padding and wave-level completion (no early eviction).

    Processes requests in fixed waves of `batch_size`:
    - Prefill pads every prompt in the wave to `max_prompt_len` in that wave.
    - Decode runs all `batch_size` rows until the LONGEST request in the wave finishes,
      wasting compute on already-finished short requests (classic Orca motivation).
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    cfg = model.config

    sync_device(device)
    t_all = time.perf_counter()

    outputs: list[list[int]] = [[] for _ in workloads]
    ttfts: list[float] = []
    itls: list[float] = []

    for wave_start in range(0, len(workloads), batch_size):
        wave = workloads[wave_start : wave_start + batch_size]
        cur_bs = len(wave)
        max_p = max(len(p) for p, _ in wave)
        max_new_wave = max(m for _, m in wave)

        # Left-pad prompts so the last prompt token of every row sits at index max_p - 1
        padded_ids = torch.zeros((cur_bs, max_p), dtype=torch.long, device=device)
        positions = torch.zeros((cur_bs, max_p), dtype=torch.long, device=device)
        for i, (prompt, _) in enumerate(wave):
            pad = max_p - len(prompt)
            padded_ids[i, pad:] = torch.tensor(prompt, dtype=torch.long, device=device)
            positions[i, pad:] = torch.arange(len(prompt), dtype=torch.long, device=device)

        # Prefill wave with naive contiguous KV cache (note: pad tokens pollute attention if unmasked,
        # so we run per-wave padded GEMM cost via NaiveKVCache and mask pad positions properly).
        # To keep outputs 100% exact while faithfully paying static-batching wave wait + full decode BS,
        # we run a wave-locked ServingEngine that does NOT evict until the whole wave finishes.
        from my_engine.core import RaggedBatch, Request
        from my_engine.kv_cache import SlotKVCache

        kv_cache = SlotKVCache(
            cfg,
            max_batch_size=cur_bs,
            max_seq_len=max_p + max_new_wave,
            device=device,
            dtype=dtype,
        )
        wave_reqs = [
            Request(
                req_id=wave_start + i,
                prompt_ids=list(prompt),
                sampling_params=SamplingParams(max_new_tokens=max_new_wave, ignore_eos=True),
                slot_idx=kv_cache.allocate_slot(),
            )
            for i, (prompt, _) in enumerate(wave)
        ]

        # Wave prefill (all prompts in wave together)
        sync_device(device)
        batch_p = RaggedBatch.build([(r, r.prompt_len) for r in wave_reqs], device=device)
        logits = model.forward_ragged(batch_p, kv_cache)
        next_toks = torch.argmax(logits, dim=-1).tolist()
        sync_device(device)
        t_first = time.perf_counter()
        for r, tok in zip(wave_reqs, next_toks):
            r.commit_computed(r.prompt_len)
            r.append_output(tok)
            ttfts.append((t_first - t_all) * 1000.0)

        prev_t = t_first
        # Wave decode: EVERY request keeps running until max_new_wave (no early eviction!)
        for step in range(1, max_new_wave):
            batch_d = RaggedBatch.build([(r, 1) for r in wave_reqs], device=device)
            logits = model.forward_ragged(batch_d, kv_cache)
            next_toks = torch.argmax(logits, dim=-1).tolist()
            sync_device(device)
            now = time.perf_counter()
            step_itl = (now - prev_t) * 1000.0
            prev_t = now
            for i, (r, tok) in enumerate(zip(wave_reqs, next_toks)):
                r.commit_computed(1)
                r.append_output(tok)
                target_len = wave[i][1]
                if step < target_len:
                    itls.append(step_itl)

        # Slice each request's output back to its actual requested max_new_tokens
        for i, (r, (_, target_len)) in enumerate(zip(wave_reqs, wave)):
            outputs[wave_start + i] = r.output_ids[:target_len]

    sync_device(device)
    total_ms = (time.perf_counter() - t_all) * 1000.0
    total_out = sum(len(o) for o in outputs)
    return BenchSummary(
        name=f"Static Waves (B={batch_size})",
        total_ms=total_ms,
        total_out_tokens=total_out,
        mean_ttft_ms=sum(ttfts) / len(ttfts),
        mean_itl_ms=sum(itls) / len(itls) if itls else 0.0,
        p99_itl_ms=percentile(itls, 99),
        max_itl_ms=max(itls) if itls else 0.0,
        outputs=outputs,
    )


def run_continuous_batch(
    model: CausalLM,
    workloads: list[tuple[list[int], int]],
    *,
    name: str,
    max_batch_size: int,
    max_seq_len: int,
    max_tokens_per_step: int,
) -> BenchSummary:
    """Milestone 1 ServingEngine with continuous batching + configurable chunked prefill budget."""
    engine = ServingEngine(
        model,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
        max_tokens_per_step=max_tokens_per_step,
    )
    sync_device(engine.device)
    t_all = time.perf_counter()
    for prompt, max_new in workloads:
        engine.add_request(
            prompt,
            SamplingParams(temperature=0.0, max_new_tokens=max_new, ignore_eos=True),
            arrival_time=t_all,
        )

    completed, _ = engine.run_all()
    sync_device(engine.device)
    total_ms = (time.perf_counter() - t_all) * 1000.0

    outputs = [r.output_ids for r in completed]
    ttfts = [r.ttft_ms for r in completed if r.ttft_ms is not None]
    itls = [x for r in completed for x in r.itl_ms]
    return BenchSummary(
        name=name,
        total_ms=total_ms,
        total_out_tokens=sum(len(o) for o in outputs),
        mean_ttft_ms=sum(ttfts) / len(ttfts),
        mean_itl_ms=sum(itls) / len(itls) if itls else 0.0,
        p99_itl_ms=percentile(itls, 99),
        max_itl_ms=max(itls) if itls else 0.0,
        outputs=outputs,
    )


def run_staggered_stall_demo(model: CausalLM, max_tokens_per_step: int, label: str) -> None:
    """Experiment B: 6 active decode users hit by 2 sudden 384-token prompts mid-stream."""
    engine = ServingEngine(
        model,
        max_batch_size=8,
        max_seq_len=512,
        max_tokens_per_step=max_tokens_per_step,
    )
    torch.manual_seed(99)
    # Start 6 short streaming requests
    decode_reqs = [
        engine.add_request(
            torch.randint(10, 1000, (16,)).tolist(),
            SamplingParams(temperature=0.0, max_new_tokens=32, ignore_eos=True),
        )
        for _ in range(6)
    ]

    # Run 5 decode iterations so all 6 users are smoothly streaming
    for _ in range(5):
        engine.step()

    # Suddenly 2 huge 384-token prompts arrive!
    for _ in range(2):
        engine.add_request(
            torch.randint(10, 1000, (384,)).tolist(),
            SamplingParams(temperature=0.0, max_new_tokens=8, ignore_eos=True),
        )

    engine.run_all()

    decode_itls = [x for r in decode_reqs for x in r.itl_ms]
    mean_itl = sum(decode_itls) / len(decode_itls)
    p99_itl = percentile(decode_itls, 99)
    max_itl = max(decode_itls)
    print(
        f"{label:<32} | mean ITL: {mean_itl:6.2f} ms | "
        f"p99 ITL: {p99_itl:6.2f} ms | max stall: {max_itl:6.2f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 Benchmark: Continuous Batching & Chunked Prefill")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = pick_device(args.device)
    dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32

    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=32000,
        hidden_size=512,
        intermediate_size=1376,
        num_layers=8,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
        tie_word_embeddings=True,
        eos_token_id=None,
    )
    model = CausalLM(cfg).to(device=device, dtype=dtype).eval()
    print(
        f"Model: L={cfg.num_layers}, H={cfg.hidden_size}, n_q={cfg.num_q_heads}, "
        f"n_kv={cfg.num_kv_heads}, V={cfg.vocab_size} on {device} ({dtype})"
    )

    # Warmup
    _ = BaselineEngine(model).generate_with_cache(
        [1, 2, 3, 4], SamplingParams(max_new_tokens=4, ignore_eos=True)
    )

    # 16 skewed mixed-length requests (short & long prompts + short & long outputs)
    torch.manual_seed(42)
    specs = [
        (24, 10), (32, 64), (16, 8), (128, 12),
        (20, 14), (256, 16), (32, 8), (48, 56),
        (16, 10), (192, 12), (24, 60), (40, 8),
        (28, 12), (160, 16), (20, 10), (64, 48),
    ]
    workloads = [
        (torch.randint(10, 1000, (p_len,)).tolist(), out_len)
        for p_len, out_len in specs
    ]

    print(
        f"\n=== Experiment A: {len(workloads)} Skewed Mixed-Length Requests "
        f"(total output = {sum(o for _, o in specs)} tokens) ==="
    )
    m0 = run_sequential_m0(model, workloads)
    static = run_static_padding_batch(model, workloads, batch_size=args.batch_size)
    cont_unchunked = run_continuous_batch(
        model,
        workloads,
        name=f"Continuous (B={args.batch_size}, unchunked)",
        max_batch_size=args.batch_size,
        max_seq_len=512,
        max_tokens_per_step=4096,
    )
    cont_chunked = run_continuous_batch(
        model,
        workloads,
        name=f"Continuous (B={args.batch_size}, chunk=64)",
        max_batch_size=args.batch_size,
        max_seq_len=512,
        max_tokens_per_step=64,
    )

    print(
        f"\n{'Engine':<30} | {'Total (ms)':>10} | {'Out tok/s':>9} | {'Speedup':>7} | "
        f"{'Mean TTFT':>9} | {'Mean ITL':>8} | {'p99 ITL':>8} | Match"
    )
    print("-" * 108)
    for res in [m0, static, cont_unchunked, cont_chunked]:
        speedup = m0.total_ms / res.total_ms if res.total_ms > 0 else 0.0
        exact = res.outputs == m0.outputs
        print(
            f"{res.name:<30} | {res.total_ms:>10.1f} | {res.out_tok_per_sec:>9.1f} | "
            f"{speedup:>6.2f}x | {res.mean_ttft_ms:>7.1f}ms | {res.mean_itl_ms:>6.2f}ms | "
            f"{res.p99_itl_ms:>6.2f}ms | {'OK' if exact else 'DIFF'}"
        )

    print("\n=== Experiment B: Staggered Arrival (6 Active Decodes + Two Sudden 384-tok Prompts) ===")
    run_staggered_stall_demo(model, max_tokens_per_step=4096, label="No Chunking (budget=4096)")
    run_staggered_stall_demo(model, max_tokens_per_step=128, label="Chunked Prefill (budget=128)")
    run_staggered_stall_demo(model, max_tokens_per_step=64, label="Chunked Prefill (budget=64)")


if __name__ == "__main__":
    main()
