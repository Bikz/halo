"""Admission for retaining the activations of a suffix of checkpointed decoder calls."""

import logging
from contextlib import contextmanager

import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.models.attention.sdpa_flex_sliding import MATMUL_GLOBAL_BUDGET_BYTES
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.gradient_checkpointing_plan import EP_BUDGET_FRACTION
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import get_global_rank, get_global_world_size

logger = logging.getLogger(__name__)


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
    # A split fragment or a free still waiting on a stream cannot back a new allocation.
    idle = reserved - stats["active_bytes.all.current"] - stats["inactive_split_bytes.all.current"]
    return max(0, min(free, limit - reserved) + max(0, idle))


def _retained_layers(costs, spare):
    """Spend from the end so saves leave the graph before checkpoint replay needs its workspace."""
    count = 0
    for cost in reversed(costs):
        if cost > spare:
            break
        spare -= cost
        count += 1
    return count


def _gemma4_costs(cfg, shape, logit_width, packets, owners, local, unshard):
    b, s = shape
    t = b * s
    h, k, heads = cfg.hidden_size, cfg.top_k_experts, cfg.num_attention_heads
    # Every owner can receive every active token. Sorting expands it once per local assignment.
    unit = 4 * h + 6 * cfg.moe_intermediate_size + 16 * k + 64
    routed = packets * (2 * h + 16 * k + 64)
    peak_experts = 2 * unit * packets * min(k, cfg.num_experts // owners)
    credit = (5 * k * packets + 4 * owners - 1) // (4 * owners)
    # Native RMS inputs, residuals, gate/up and product, router probabilities, indices and statistics.
    common = t * (22 * h + 6 * cfg.intermediate_size + 4 * cfg.num_experts + 24 * k + 32 * heads + 256)
    padded = b * ((s + 127) // 128 * 128)
    costs = []
    for i, kind in enumerate(cfg.layer_types):
        spec = cfg.per_layer_config[i]
        q, kv = heads * spec.head_dim, spec.num_key_value_heads * spec.head_dim
        if kind == "sliding_attention":
            attention = (4 * q + 4 * kv) * (t + padded)
        elif 6 * heads * t * s <= MATMUL_GLOBAL_BUDGET_BYTES:
            # The global matmul keeps both the FP32 softmax and its BF16 copy.
            attention = t * (6 * q + 8 * kv + (6 * heads + 1) * s)
        else:
            attention = t * (10 * q + 4 * kv + s)
        costs.append(common + attention + credit * unit)
    checkpoints = len(costs) * (4 * h * t + routed)
    # Native BF16 softcap and the strided logprob backward need three planes. Reserve a fourth
    # for a contiguous copy. The logit head, replay scratch and Adam state have distinct peaks.
    head = b * logit_width * cfg.vocab_size * 8 + 2 * h * cfg.vocab_size
    backward = local + max(peak_experts, 2 * max(costs), 4 * h * cfg.vocab_size)
    return unshard + checkpoints + max(head, backward, 3 * local), costs, credit


def _eligible(layer, owners):
    scoped = getattr(layer, "_gradient_checkpointing_func", None)
    fn = getattr(scoped, "__wrapped__", None)
    bank = getattr(layer, "experts", None)
    return (
        layer.training
        and layer.gradient_checkpointing
        and getattr(scoped, "_ep_scoped", False)
        and getattr(fn, "func", None) is checkpoint
        and fn.keywords == {"use_reentrant": True}
        and isinstance(bank, EPGemma4MoELayer)
        and bank.ep_size == owners
        and bank.ep_config.grouped_gemm_enabled
        and bank.expert_tp_size == 1
        and not bank.fp32_experts
        and not layer.self_attn.is_kv_shared_layer
        and not layer.self_attn.attention_dropout
        and getattr(layer.input_layernorm, "native_rms_casting_mode", None) == "gemma"
    )


def _local_plan(model, input_ids, logit_width, dispatch):
    """COLLECTIVE over senders. A local zero still participates in the subsequent admission vote."""
    device = input_ids.device
    owners = get_global_world_size()
    rows = [0] * owners
    rows[get_global_rank()] = dispatch.indices.numel()
    active = sum(rank_max(rows))
    available = int(_headroom(device) * EP_BUDGET_FRACTION)
    dispatch.budget = available
    if not available or not active or owners < 2 or torch.compiler.is_compiling():
        return (), 0, 0
    if hasattr(model, "_original_forward") or torch.is_autocast_enabled("cuda"):
        # Accelerate can upcast the output logits to FP32 on mixed-precision forwards.
        return (), 0, 0
    body = backbone_with_layers(model)
    layers = list(decoder_layers(body)) if body is not None else []
    if not layers or not all(_eligible(layer, owners) for layer in layers):
        return (), 0, 0
    cfg = layers[0].config
    if len(layers) != len(cfg.layer_types) or cfg.use_double_wide_mlp or cfg.num_kv_shared_layers:
        return (), 0, 0
    local = unshard = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.dtype != torch.bfloat16 or p.device != device:
            return (), 0, 0
        shard = to_local(p)
        local += shard.nbytes
        if shard is not p:
            # FSDP2 gathers equal leading-dimension chunks, including any final padding.
            if not p.ndim or p.shape[0] == 0:
                return (), 0, 0
            rows = ((p.shape[0] + owners - 1) // owners) * owners
            unshard += rows * (p.nbytes // p.shape[0])
    fixed, costs, credit = _gemma4_costs(cfg, input_ids.shape, logit_width, active, owners, local, unshard)
    return layers, _retained_layers(costs, available - fixed), credit


@contextmanager
def gemma4_retention(model, input_ids, logit_width, dispatch):
    """COLLECTIVE for compact training. Only the local, communication-free expert work may spill independently."""
    if dispatch is None or not torch.is_grad_enabled() or in_backward_pass() or active_recompute_scope() is not None:
        yield
        return
    layers, count, credit = _local_plan(model, input_ids, logit_width, dispatch)
    (count,) = rank_min([count])
    kept = layers[-count:] if count else ()
    writers = [layer.self_attn for layer in kept if layer.self_attn.store_full_length_kv]
    try:
        # The prefix checkpoints hold the shared KV dictionary. An unused assistant cache written
        # by a retained block would point back into that graph and keep every earlier handle alive.
        for writer in writers:
            writer.store_full_length_kv = False
        if layers and logger.isEnabledFor(logging.INFO):
            dispatch.owner_load = []
        if count:
            dispatch.remaining_assignments = count * credit
        for layer in kept:
            layer.gradient_checkpointing = False
        yield
    finally:
        dispatch.remaining_assignments = None
        for writer in writers:
            writer.store_full_length_kv = True
        for layer in kept:
            layer.gradient_checkpointing = True
        if dispatch.owner_load:
            logger.info(
                "Gemma retention rank=%d budget=%d kept=%d credit=%d spills=%d assignments=%s",
                get_global_rank(),
                dispatch.budget,
                count,
                credit,
                dispatch.spills,
                dispatch.owner_load,
            )
        dispatch.owner_load = None
