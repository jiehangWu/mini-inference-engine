# my_engine — Mini LLM Inference Engine Learning Project

Built step by step from scratch in PyTorch to master LLM serving internals from raw tensors up to modern serving optimizations.

## Milestones

- [x] **M0 — Baseline Engine & Naive KV Cache**: Raw PyTorch Llama/Qwen2/Qwen3 transformer, naive contiguous KV cache, greedy/top-p sampler, correctness tests, and TTFT/TPOT/tok/s benchmark comparing no-cache vs. KV-cache.
- [x] **M1 — Continuous Batching & Chunked Prefill**: `Request` cursor + ragged 1-D flattening (`cu_seqlens_q`), reusable `SlotKVCache`, decode-first iteration-level `Scheduler` with token-budget chunked prefill, and multi-request benchmark.
- [ ] **M2 — Paged KV Cache**: Fixed-size KV blocks, per-request `page_table`, paged attention.
- [ ] **M3 — Radix Prefix Cache**: Prefix tree over token blocks, node splitting, `lock_ref`, LRU leaf eviction.
- [ ] **M4 — CUDA Graph Capture** *(cloud GPU / Modal)*: Padded decode buckets, static buffers, replay.
- [ ] **M5 — Speculative Decoding**: Draft + parallel target verification, exact rejection sampling, KV cache rollback.

## Quick Commands

```bash
cd my_engine
uv run pytest
uv run python benchmarks/bench_m0.py
uv run python benchmarks/bench_m1.py
```
