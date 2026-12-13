#!/usr/bin/env python
"""Gemma 4 offline GRPO keeps projection shapes while reducing expert traffic and attention calls."""

from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import flex_attention as flex_api

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer, gemma4_active_tokens
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention import sdpa_flex_sliding as sliding
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.grpo.offline import retention
from halo.trainers.grpo.offline.offline_rules import selects_gemma4_tokens
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.flex_sliding import no_device_check
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config, offline_grpo_dataset
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


@pytest.fixture
def trainer(tmp_path):
    torch.manual_seed(35)
    tokenizer = make_offline_tokenizer()
    model = tiny_family_model(
        TINY_MOE_VLM_FAMILIES["gemma4"],
        tokenizer,
        overrides={
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "hidden_size_per_layer_input": 0,
        },
    ).float()
    model.config._attn_implementation = register_flex_sliding_attention()
    args = offline_grpo_config(
        str(tmp_path),
        steps=1,
        save_steps=1,
        seed=35,
        kl_beta=0.0,
        evaluate=False,
        save=False,
        per_device_train_batch_size=4,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        use_cpu=True,
        bf16=False,
    )
    return OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=offline_grpo_dataset(4),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
    )


@pytest.mark.parametrize("layout", ["ordinary", "single", "empty", "gapped", "gapped-bool"])
def test_the_decoder_retains_its_grid_and_recomputation_routes_the_same_needed_tokens(trainer, layout):
    empty = layout == "empty"
    model = trainer.model
    layers = model.model.language_model.layers
    for block in layers:
        block.experts = EPGemma4MoELayer(block.experts, single_process_ep_config(block.experts.num_experts))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    lengths = [(1, 8), (5, 2), (7, 0), (3, 7)]
    if layout == "single":
        lengths = [(p, min(c, 1)) for p, c in lengths]
    batch = trainer.data_collator(
        [
            {
                "prompt_input_ids": list(range(3, 3 + p)),
                "completion_input_ids": [] if empty else list(range(4, 4 + c)),
                "group_id": i,
                "group_size": 2,
                "advantage": 1.0 - i,
            }
            for i, (p, c) in enumerate(lengths)
        ]
    )
    ids, mask, keep = trainer._joined_rows(batch)
    gapped = layout.startswith("gapped")
    if gapped:
        mask[0, -keep + 1] = 0
        mask[1, -keep - 1] = 0
    if layout == "gapped-bool":
        ids = ids * mask
        mask = mask.bool().repeat_interleave(2, dim=1)[:, ::2]
    original = mask.clone()
    targets = mask[:, -keep:]

    def score(training):
        model.train(training)
        model.zero_grad(set_to_none=True)
        values = trainer._get_per_token_logps(model, ids, mask, keep) * targets
        (values * torch.arange(1, 1 + keep)).sum().backward()
        return values.detach(), {name: p.grad for name, p in model.named_parameters() if p.grad is not None}

    calls = []
    model.register_forward_pre_hook(lambda _m, _a, kw: calls.append(kw), with_kwargs=True)
    expert = layers[0].experts
    with patch.object(expert, "_dispatch_compute_combine", wraps=expert._dispatch_compute_combine) as dispatch:
        reference, dense_grads = score(False)
        actual, grads = score(True)
    assert mask.equal(original)
    assert calls[1]["input_ids"].equal(ids) and calls[1]["attention_mask"].equal(mask)
    assert "group_flex_rows" not in calls[0] and calls[1]["group_flex_rows"]
    assert calls[0]["logits_to_keep"] == calls[1]["logits_to_keep"] == keep + 1
    required = mask.bool().clone()
    rows, cols = targets.nonzero(as_tuple=True)
    required[rows, cols + ids.size(1) - keep - 1] = True
    assert int((required & ~mask.bool()).sum()) == (2 if gapped else 0)
    padded, forward, replay = [call.args for call in dispatch.call_args_list]
    for full, compact, repeated in zip(padded[:3], forward[:3], replay[:3], strict=True):
        assert compact.equal(full[required.flatten()]) and repeated.equal(compact)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    assert grads.keys() == dense_grads.keys() and grads
    for name in grads:
        torch.testing.assert_close(grads[name], dense_grads[name], atol=1e-5, rtol=1e-5, msg=name)
    assert any(g.count_nonzero() for g in grads.values()) != empty

    states = [(layer.gradient_checkpointing, layer.self_attn.store_full_length_kv) for layer in layers]
    with (
        patch.object(retention, "_local_plan", return_value=(list(layers), len(layers), 5)),
        patch.object(retention, "rank_min", return_value=[1]) as vote,
        patch.object(expert, "_dispatch_compute_combine", wraps=expert._dispatch_compute_combine) as prefix,
        patch.object(
            layers[-1].experts, "_dispatch_compute_combine", wraps=layers[-1].experts._dispatch_compute_combine
        ) as tail,
    ):
        torch.testing.assert_close(score(True), (actual, grads), rtol=0, atol=0)
        vote.assert_called_once_with([len(layers)])
        assert prefix.call_count == 2 and tail.call_count == 1
    assert states == [(layer.gradient_checkpointing, layer.self_attn.store_full_length_kv) for layer in layers]


def test_empty_receiver_retries_from_the_start_even_when_only_a_peer_was_empty(trainer):
    model = trainer.model.train()
    layers = model.model.language_model.layers
    for layer in layers:
        layer.experts = EPGemma4MoELayer(layer.experts, single_process_ep_config(layer.experts.num_experts))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    expert = layers[0].experts
    ids = torch.tensor([[0, 4, 5, 0], [3, 4, 6, 7]])
    mask = ids.ne(0)

    with gemma4_active_tokens(mask) as local:
        expert._compute_experts(
            torch.empty(0, expert.hidden_dim),
            torch.empty(0, 2, dtype=torch.long),
            torch.empty(0, 2),
            torch.float32,
            recv_counts=None,
        )
    assert local.needs_dense_dispatch()

    def run(compact):
        model.zero_grad()
        trainer._select_gemma4_tokens = compact
        scores = trainer._get_per_token_logps(model, ids, mask, 2)
        (scores * mask[:, -2:]).sum().backward()
        return scores.detach(), {k: p.grad for k, p in model.named_parameters() if p.grad is not None}

    expected = run(False)
    calls = []
    model.register_forward_pre_hook(lambda _m, _args, kw: calls.append(kw), with_kwargs=True)
    with (
        patch("halo.distributed.expert_parallel.families.gemma4.rank_max", return_value=[1]) as vote,
        patch("halo.trainers.grpo.offline.trainer._warned", set()),
        patch("halo.trainers.grpo.offline.trainer.is_global_main_process", side_effect=[False, True, True]),
        patch("halo.trainers.grpo.offline.trainer.logger.warning") as warning,
    ):
        actual = run(True)
        vote.assert_called_once_with([0])
        warning.assert_not_called()
        run(True)
        run(True)
    warning.assert_called_once()
    assert "Retrying the padded forward" in warning.call_args.args[0]
    assert [kw.get("group_flex_rows", False) for kw in calls] == [True, False] * 3
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_live_functional_attention_dropout_and_balancing_keep_padded_scoring(trainer):
    model, args, parallelism = trainer.model, trainer.args, trainer.parallelism_config
    assert selects_gemma4_tokens(model, args, parallelism, "none")
    assert not selects_gemma4_tokens(model, args, parallelism, "bias_update")
    for alpha in (0.0, 5.0):
        with patch.object(args, "neftune_noise_alpha", alpha):
            assert not selects_gemma4_tokens(model, args, parallelism, "none")
    with patch.object(model.config.get_text_config(), "output_router_logits", True, create=True):
        assert not selects_gemma4_tokens(model, args, parallelism, "none")
    with patch.object(parallelism, "expert_lora", object()):
        assert not selects_gemma4_tokens(model, args, parallelism, "none")
    with patch.object(model.model.language_model.layers[0].self_attn, "attention_dropout", 0.1):
        assert not selects_gemma4_tokens(model, args, parallelism, "none")


@pytest.mark.parametrize(("n", "group"), [(137, sliding._ROWS_PER_CALL), (256, 2)])
def test_aligned_flex_tiles_isolate_rows_and_reuse_the_single_sequence_layout(n, group):
    torch.manual_seed(43)
    ids = torch.arange(n)
    left = torch.tensor([0, 6, 30])[:, None, None]
    span = ids[:, None] - ids[None]
    mask = ((ids >= left) & (span >= 0) & (span < 128))[:, None]
    x = [torch.randn(3, n, h, 16, dtype=torch.float64).transpose(1, 2).requires_grad_() for h in (2, 1, 1)]
    aligned = sliding.row_block_masks(mask, group)
    assert len(sliding.row_block_masks(mask)) == len(x[0])
    assert aligned is sliding.row_block_masks(mask, group)
    with (
        patch.object(flex_api, "_validate_device", no_device_check),
        patch.object(sliding, "_compiled_flex", wraps=flex_api.flex_attention) as kernel,
    ):
        actual = sliding._block_sparse_attention(*x, aligned, 0.125, group)
    for call, rows in zip(kernel.call_args_list, mask.split(group), strict=True):
        for tensor in call.args:
            assert tensor.is_contiguous() and tensor._base is None
            assert tensor.shape[0] == 1 and tensor.shape[-2] == len(rows) * 256
    q, k, v = x
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=mask, scale=0.125
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected)
    seed = torch.randn_like(actual)
    seed[0].zero_()
    got = torch.autograd.grad(actual, x, seed)
    want = torch.autograd.grad(expected, x, seed)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)
        assert not a[0].count_nonzero()
    disjoint = mask.clone()
    disjoint[1, 0, -1, -2] = False
    assert sliding.row_block_masks(disjoint, group) is None


def test_suffix_releases_the_kv_writer_even_when_the_forward_raises(trainer):
    layers = list(trainer.model.train().model.language_model.layers)
    enable_scoped_gradient_checkpointing(trainer.model, gradient_checkpointing_kwargs={"use_reentrant": True})
    ids = torch.ones(2, 7, dtype=torch.long)
    writers = [layer.self_attn for layer in layers if layer.self_attn.store_full_length_kv]
    assert writers
    with (
        gemma4_active_tokens(ids.bool()) as dispatch,
        patch.object(retention, "_local_plan", return_value=(layers, len(layers), 5)),
    ):
        with (
            pytest.raises(RuntimeError, match="interrupted"),
            retention.gemma4_retention(trainer.model, ids, 2, dispatch),
        ):
            assert all(not layer.gradient_checkpointing for layer in layers)
            assert all(not writer.store_full_length_kv for writer in writers)
            assert dispatch.remaining_assignments == 5 * len(layers)
            raise RuntimeError("interrupted")
        assert dispatch.remaining_assignments is None
        assert all(layer.gradient_checkpointing for layer in layers)
        assert all(writer.store_full_length_kv for writer in writers)


def test_budget_excludes_split_blocks_pending_frees_and_anything_past_the_allocator_limit(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (40, 200))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda dev: 0.75)
    stats = {
        "reserved_bytes.all.current": 130,
        "active_bytes.all.current": 100,
        "inactive_split_bytes.all.current": 22,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda dev: stats)
    assert retention._headroom(device) == 28
    assert retention._retained_layers([3, 18, 10], 28) == 2
    assert retention._retained_layers([3, 18, 10], 27) == 1
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert retention._headroom(device) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
