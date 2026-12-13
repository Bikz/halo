"""Causal prefixes, empty replies and positions across document boundaries."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from trl.trainer.utils import selective_log_softmax

from halo.trainers.grpo.offline import qwen3_rows as rows
from tests.common.models import TINY_QWEN3_CONFIG


@pytest.mark.parametrize("empty", [False, True])
def test_each_answer_reads_only_its_prefix(monkeypatch, empty):
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(Qwen3Config(**(TINY_QWEN3_CONFIG | {"head_dim": 64, "attn_implementation": "sdpa"})))
    args = SimpleNamespace(bf16=True, disable_dropout=True, kl_beta=0.0, use_chunked_grpo_logprobs=False)
    pc = SimpleNamespace(world_size=1)
    monkeypatch.setattr(rows, "is_hopper_gpu", lambda: True)
    monkeypatch.setattr(rows, "flash_kernel", lambda impl: None)
    assert rows.can_pack_qwen3(model, args, pc)
    for attr, value in [(model.model.rotary_emb, "dynamic"), (model.model.rotary_emb, "longrope")]:
        with monkeypatch.context() as m:
            m.setattr(attr, "rope_type", value)
            assert not rows.can_pack_qwen3(model, args, pc)
    ids = torch.arange(1, 19).reshape(3, 6)
    mask = torch.tensor([[0, 0, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [0, 1, 1, 0, 0, 0]])
    if empty:
        mask[:, 3:] = 0

    def varlen(module, q, k, v, padding, **kwargs):
        assert padding is None and kwargs["deterministic"]
        cu = kwargs["cu_seq_lens_q"]
        assert cu.tolist() == ([0, 1, 4, 6] if empty else [0, 1, 6, 8])
        assert torch.equal(cu, kwargs["cu_seq_lens_k"])
        doc = torch.arange(3).repeat_interleave(cu.diff())
        allowed = (doc[:, None] == doc).tril()
        result = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        return result.transpose(1, 2).contiguous(), None

    def gradients(values):
        model.zero_grad(set_to_none=True)
        (values * mask[:, 3:]).sum().backward()
        return values * mask[:, 3:], [p.grad for p in model.parameters()]

    logits = model(ids, attention_mask=mask, use_cache=False).logits
    reference = gradients(selective_log_softmax(logits[:, 2:-1], ids[:, 3:]))
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_3", varlen)
    monkeypatch.setattr(model, "_check_and_adjust_attn_implementation", lambda impl, **kw: impl)
    with rows.qwen3_training_attention(model):
        actual = gradients(rows.qwen3_logps(model, ids, mask, 3))
    assert model.config._attn_implementation == "sdpa"
    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
