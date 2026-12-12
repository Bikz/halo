"""Admit a suffix of plain Qwen3 decoder calls under a single-device BF16 training budget."""

from contextlib import contextmanager

import torch
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3ForCausalLM


def _headroom(device):
    if (
        device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
        or torch.cuda.get_allocator_backend() != "native"
    ):
        return 0
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    reserved = stats["reserved_bytes.all.current"]
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    # Reuse only idle whole segments. Split fragments and in-flight frees cannot fund a new allocation.
    idle = reserved - stats["active_bytes.all.current"] - stats["inactive_split_bytes.all.current"]
    return max(0, min(free, limit - reserved) + max(0, idle))


def _costs(config, tokens, sites, weights):
    """Bytes still to commit, plus a charge per retained block. Weights are already resident."""
    h, d = config.hidden_size, config.head_dim
    heads = config.num_attention_heads + config.num_key_value_heads
    # Per token: residuals and both FP32 RMS norms, five BF16 SwiGLU planes, normalized and rotated
    # Q/K plus V and attention output, then inverse norms, softmax statistics and row metadata.
    block = tokens * (24 * h + 10 * config.intermediate_size + 16 * (d + 1) * heads + 128)
    # Reserve every checkpoint boundary, final norm/rotary and one replay overlapping backward scratch.
    decoder = tokens * (2 * h * config.num_hidden_layers + 16 * (h + d) + 64) + 2 * block
    # Selected hidden rows plus four FP32 vocabulary planes for logits, normalization and their gradients.
    loss = sites * (4 * h + 16 * config.vocab_size + 64)
    # Count both AdamWBF16 moments even before first use, every grad and two transient embedding/head
    # gradients. Tied weights count once in parameters(), but have two backward producers.
    return 3 * weights + 4 * h * config.vocab_size + decoder + loss, block


def _ordinary_checkpoint(layer):
    fn = getattr(layer, "_gradient_checkpointing_func", None)
    if getattr(fn, "_ep_scoped", False):
        fn = fn.__wrapped__
    return (
        layer.training
        and layer.gradient_checkpointing
        and getattr(fn, "func", None) is checkpoint
        and fn.keywords == {"use_reentrant": False}
    )


def _suffix(model, ids, positions):
    # The offline caller owns the single-device, no-adapter, varlen FA3 and use_cache=False contract.
    base = getattr(model, "module", model)
    if (
        type(base) is not Qwen3ForCausalLM
        or not model.training
        or not torch.is_grad_enabled()
        or getattr(base, "peft_config", None)
        or base.config.attention_dropout
        or base.config._attn_implementation != "flash_attention_3"
        or ids.device != positions.device
        or positions.ndim != 1
    ):
        return ()
    layers = base.model.layers
    if len(layers) != base.config.num_hidden_layers or not all(map(_ordinary_checkpoint, layers)):
        return ()
    weights = 0
    for p in base.parameters():
        if p.dtype != torch.bfloat16 or p.device != ids.device or not p.requires_grad:
            return ()
        weights += p.nbytes
    fixed, block = _costs(base.config, ids.numel(), positions.numel(), weights)
    spare = _headroom(ids.device) * 4 // 5 - fixed
    count = min(len(layers), spare // block) if block else 0
    # A retained suffix backpropagates first, releasing its saves before the checkpointed prefix replays.
    return list(layers)[-count:] if count > 0 else ()


@contextmanager
def qwen3_retention(model, input_ids, selected_logit_positions):
    """Temporarily suppress checkpointing only on admitted layers. Always invoke the original wrapped model."""
    layers = _suffix(model, input_ids, selected_logit_positions)
    try:
        for layer in layers:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer in layers:
            layer.gradient_checkpointing = True
