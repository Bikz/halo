"""Packed Glimmer scoring retains the padded RoPE phase and projects only prediction sites."""

from types import SimpleNamespace

import pytest
import torch
from transformers import MuseGlimmerConfig, Qwen3Config

from halo.trainers.grpo.offline.offline_rules import supports_indexed_logits
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import ragged_round, stacked
from tests.common.tiny_models import TINY_MUSE_GLIMMER_FAMILY, tiny_family_model


def test_indexed_logits_require_an_isolated_full_policy():
    args = SimpleNamespace(
        use_chunked_grpo_logprobs=False, disable_dropout=True, kl_beta=0.0, per_device_train_batch_size=4
    )
    mesh = SimpleNamespace(is_cp_mode=False, is_pp_mode=False, is_tp_mode=False)
    config = MuseGlimmerConfig()
    assert supports_indexed_logits(args, mesh, config, "flash_attention_4")
    assert not supports_indexed_logits(args, mesh, Qwen3Config(), "flash_attention_4")
    assert not supports_indexed_logits(args, mesh, config, "sdpa")
    for changes in (
        {"use_chunked_grpo_logprobs": True},
        {"disable_dropout": False},
        {"kl_beta": 0.1},
        {"per_device_train_batch_size": 1},
    ):
        assert not supports_indexed_logits(
            SimpleNamespace(**(vars(args) | changes)), mesh, config, "flash_attention_4"
        )
    for axis in vars(mesh):
        assert not supports_indexed_logits(
            args, SimpleNamespace(**(vars(mesh) | {axis: True})), config, "flash_attention_4"
        )


@pytest.mark.parametrize("lengths", [[1, 7, 11, 4], [0, 3, 0, 5], [0, 0, 0, 0]])
def test_packed_full_logits_match_padded_scores_and_gradients(lengths):
    torch.manual_seed(173)
    model = tiny_family_model(TINY_MUSE_GLIMMER_FAMILY).double().train()
    model.config._attn_implementation = model.config.text_config._attn_implementation = "sdpa"
    model.config.use_cache = model.config.text_config.use_cache = False
    host = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    host._use_chunked_grpo_logprobs = False
    host._pp_runner = None
    batch = ragged_round([2, 7, 1, 3], [max(length, 1) for length in lengths], vocab=120, seed=47)
    batch["completion_mask"][torch.tensor(lengths) == 0] = 0
    ids, mask, keep = stacked(batch)
    ids = ids.repeat_interleave(2, dim=1)[:, ::2]
    cm = batch["completion_mask"]

    def run(indexed, inputs):
        host._index_packed_logits = indexed
        model.zero_grad(set_to_none=True)
        scores = host._get_per_token_logps(model, inputs, mask, keep) * cm
        (scores * batch["advantages"][:, None]).sum().backward()
        return scores.detach(), {k: v.grad.detach() for k, v in model.named_parameters() if v.grad is not None}

    ref, grads = run(False, ids)
    calls = []
    handle = model.register_forward_pre_hook(lambda _, args, kwargs: calls.append(kwargs), with_kwargs=True)
    actual, packed_grads = run(True, ids)
    handle.remove()
    assert len(calls) == 1
    call = calls[0]
    assert call["use_cache"] is False
    assert call["logits_to_keep"].numel() == sum(max(length, 1) for length in lengths)
    assert call["cu_seq_lens_q"].tolist() == call["cu_seq_lens_k"].tolist()
    assert call["cu_seq_lens_q"].numel() == len(lengths) + 1
    if all(lengths):
        assert torch.equal(call["position_ids"][0], mask.nonzero()[:, 1])
        assert torch.equal(call["input_ids"][0], ids[mask.bool()])
    torch.testing.assert_close(actual, ref, atol=2e-6, rtol=1e-5)
    assert grads and packed_grads.keys() == grads.keys()
    for name, grad in grads.items():
        torch.testing.assert_close(packed_grads[name], grad, atol=1e-6, rtol=1e-5)
    changed = ids.clone()
    changed[0] += 1
    other, _ = run(True, changed)
    torch.testing.assert_close(other[1:], actual[1:], rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
