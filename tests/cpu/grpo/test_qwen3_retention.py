"""A Qwen3 retained suffix must keep both the gradient and HF's next checkpointed call intact."""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.grpo.offline import qwen3_retention as retention
from tests.common.models import TINY_QWEN3_CONFIG


def test_qwen3_budget_retains_only_affordable_layers_and_restores_on_error(monkeypatch):
    torch.manual_seed(45)
    config = Qwen3Config(**(TINY_QWEN3_CONFIG | {"num_hidden_layers": 4, "tie_word_embeddings": True}))
    model = Qwen3ForCausalLM(config).bfloat16().train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    # One document, causal SDPA at the FlashAttention boundary. The model and HF checkpoint dispatch are real.
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flash_attention_3", ALL_ATTENTION_FUNCTIONS["sdpa"])
    config._attn_implementation = "flash_attention_3"
    ids, sites = torch.arange(1, 12)[None], torch.tensor([0, 2, 6, 9])
    layers = model.model.layers
    functions = [layer._gradient_checkpointing_func for layer in layers]
    params = list(model.parameters())
    fixed, block = retention._costs(config, ids.numel(), sites.numel(), sum(p.nbytes for p in params))
    threshold = (5 * (fixed + 2 * block) + 3) // 4
    monkeypatch.setattr(retention, "_headroom", lambda _: threshold)
    with pytest.raises(RuntimeError, match="injected"):
        with retention.qwen3_retention(model, ids, sites):
            assert [layer.gradient_checkpointing for layer in layers] == [True, True, False, False]
            raise RuntimeError("injected")
    assert all(layer.gradient_checkpointing for layer in layers)
    counts = [0] * len(layers)

    def count(module, _):
        counts[module.layer_idx] += 1

    for layer in layers:
        layer.self_attn.register_forward_pre_hook(count)

    def run(free):
        model.zero_grad(set_to_none=True)
        counts[:] = [0] * len(layers)
        monkeypatch.setattr(retention, "_headroom", lambda _: free)
        with retention.qwen3_retention(model, ids, sites):
            logits = model(input_ids=ids, logits_to_keep=sites, use_cache=False).logits
        logits.float().square().mean().backward()
        assert all(layer.gradient_checkpointing for layer in layers)
        assert [layer._gradient_checkpointing_func for layer in layers] == functions
        return logits.detach(), [p.grad.clone() for p in params]

    expected = run(0)
    assert counts == [2, 2, 2, 2]
    for free, calls in [(threshold - 1, [2, 2, 2, 1]), (threshold, [2, 2, 1, 1]), (10 * threshold, [1] * 4)]:
        torch.testing.assert_close(run(free), expected, rtol=0, atol=0)
        assert counts == calls
    with torch.no_grad(), retention.qwen3_retention(model, ids, sites):
        assert all(layer.gradient_checkpointing for layer in layers)
    layers[0].gradient_checkpointing = False
    with retention.qwen3_retention(model, ids, sites):
        assert [layer.gradient_checkpointing for layer in layers] == [False, True, True, True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
