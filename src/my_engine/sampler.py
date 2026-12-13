from __future__ import annotations

import torch

from .config import SamplingParams


@torch.inference_mode()
def sample_next_token(
    logits: torch.Tensor,
    params: SamplingParams,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one next token ID per sequence from logits of shape [B, vocab_size].

    Returns:
        next_tokens: [B] int64 tensor
    """
    if params.is_greedy:
        return torch.argmax(logits, dim=-1)

    scaled = logits.float() / params.temperature

    if 0 < params.top_k < scaled.shape[-1]:
        top_vals, _ = torch.topk(scaled, k=params.top_k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    probs = torch.softmax(scaled, dim=-1)

    if 0.0 < params.top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token that pushes cumulative prob past top_p
        drop_mask = (cum_probs - sorted_probs) > params.top_p
        sorted_probs = sorted_probs.masked_fill(drop_mask, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return sorted_idx.gather(-1, sampled_pos).squeeze(-1)

    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
