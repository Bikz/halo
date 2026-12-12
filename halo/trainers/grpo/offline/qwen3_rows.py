"""Causal teacher forcing on a flat stream of isolated Qwen3 documents."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.hardware import is_hopper_gpu
from halo.models.attention.selection import flash_kernel
from halo.trainers.grpo.offline.qwen3_retention import qwen3_retention


def can_pack_qwen3(model, args, parallelism_config) -> bool:
    """Only the native dense decoder on a single device, after all model config overrides."""
    if not (
        type(model) is Qwen3ForCausalLM
        and parallelism_config is not None
        and parallelism_config.world_size == 1
        and args.bf16
        and args.disable_dropout
        and not args.kl_beta
        and not args.use_chunked_grpo_logprobs
        and not getattr(model, "peft_config", None)
        and model.config._attn_implementation == "sdpa"
        and not model.config.attention_dropout
        and model.config.head_dim in (64, 128)
        # Omitting the last label from the inputs can change length-dependent rotary frequencies.
        and model.model.rotary_emb.rope_type == "default"
        and not model.model.has_sliding_layers
        and all(not layer.self_attn.attention_dropout for layer in model.model.layers)
        and is_hopper_gpu()
    ):
        return False
    try:
        flash_kernel("flash_attention_3")
    except ImportError:
        return False
    return True


@contextmanager
def qwen3_training_attention(model):
    """Scope the backend to the entire optimizer microstep, including backward's checkpoint replays."""
    before = model.config._attn_implementation
    try:
        model.set_attn_implementation("flash_attention_3")
        yield
    finally:
        model.set_attn_implementation(before)


def qwen3_logps(model, input_ids, attention_mask, width):
    """Each nonempty prompt precedes its right-padded answer. No token predicts across documents."""
    valid = attention_mask[:, -width:].bool()
    # The final answer token is a label only. Its prefix still contains every causal predictor.
    keep = attention_mask.to(dtype=torch.bool, copy=True)
    keep[:, -width:] = F.pad(valid[:, 1:], (0, 1))
    rows, cols = keep.nonzero(as_tuple=True)
    ids = input_ids[rows, cols].unsqueeze(0)
    cu = F.pad(keep.sum(1).cumsum(0, dtype=torch.int32), (1, 0))
    # Preserve the original padded RoPE columns, independently of the FlashAttention segment offsets.
    boundary = input_ids.size(1) - width
    sites = ((cols >= boundary - 1) & (attention_mask[rows, cols + 1].bool())).nonzero(as_tuple=True)[0]
    labels = input_ids[rows[sites], cols[sites] + 1]
    with qwen3_retention(model, ids, sites):
        logits = model(
            input_ids=ids,
            position_ids=cols[None],
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=input_ids.size(1),
            max_length_k=input_ids.size(1),
            logits_to_keep=sites,
            deterministic=True,
            use_cache=False,
        ).logits
    scores = selective_log_softmax(logits, labels[None])
    return scores.new_zeros(valid.shape).masked_scatter_(valid, scores)
