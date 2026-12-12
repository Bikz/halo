#!/usr/bin/env python
"""Gemma 4 offline GRPO keeps the padded decoder and cuts only expert traffic and completion logits."""

from unittest.mock import patch

import pytest
import torch

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.sdpa_flex_sliding import register_flex_sliding_attention
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.grpo.offline.offline_rules import selects_gemma4_tokens
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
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


@pytest.mark.parametrize("empty", [False, True])
def test_the_decoder_retains_its_grid_and_recomputation_routes_the_same_real_tokens(trainer, empty):
    model = trainer.model
    layers = model.model.language_model.layers
    for block in layers:
        block.experts = EPGemma4MoELayer(block.experts, single_process_ep_config(block.experts.num_experts))
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    batch = trainer.data_collator(
        [
            {
                "prompt_input_ids": list(range(3, 3 + p)),
                "completion_input_ids": [] if empty else list(range(4, 4 + c)),
                "group_id": i,
                "group_size": 2,
                "advantage": 1.0 - i,
            }
            for i, (p, c) in enumerate([(1, 8), (5, 2), (7, 0), (3, 7)])
        ]
    )
    ids, mask, keep = trainer._joined_rows(batch)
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
    assert calls[1]["input_ids"].equal(ids) and calls[1]["attention_mask"].equal(mask)
    selector = calls[1]["logits_to_keep"]
    assert selector.dtype == torch.bool
    assert selector.nonzero().equal(targets.nonzero() + torch.tensor([0, ids.size(1) - keep - 1]))
    padded, forward, replay = [call.args for call in dispatch.call_args_list]
    for full, compact, repeated in zip(padded[:3], forward[:3], replay[:3], strict=True):
        assert compact.equal(full[mask.flatten().bool()]) and repeated.equal(compact)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    assert grads.keys() == dense_grads.keys() and grads
    for name in grads:
        torch.testing.assert_close(grads[name], dense_grads[name], atol=1e-5, rtol=1e-5, msg=name)
    assert any(g.count_nonzero() for g in grads.values()) != empty


def test_live_functional_attention_dropout_and_balancing_keep_padded_scoring(trainer):
    model, args, parallelism = trainer.model, trainer.args, trainer.parallelism_config
    assert selects_gemma4_tokens(model, args, parallelism, "none")
    assert not selects_gemma4_tokens(model, args, parallelism, "bias_update")
    with patch.object(model.model.language_model.layers[0].self_attn, "attention_dropout", 0.1):
        assert not selects_gemma4_tokens(model, args, parallelism, "none")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
