"""Hopper's staged copy must produce exactly the metadata of independent launches."""

import pytest
import torch

from halo.optimizers import adamw_bf16 as adam


class _CudaParameter(torch.nn.Parameter):
    @property
    def is_cuda(self):
        return True


def test_staged_singletons_keep_order_programs_scalars_and_alignment(monkeypatch):
    torch.manual_seed(477)
    copied, launched = [], []

    def pin(tensor):
        copied.append(tensor.nbytes)
        return tensor

    def launch(updates, index, scalars, programs, scale, skip, table_size):
        (update,) = updates
        expected, coeff, count = adam._launch_tables(updates)
        assert programs == count and table_size == 1
        assert torch.equal(index, expected)
        assert torch.equal(scalars.view(torch.int32), coeff.view(torch.int32))
        for tensor in (index, scalars):
            assert tensor.is_contiguous() and tensor.data_ptr() % 16 == 0
        assert update.tensors[1].data_ptr() == update.param.grad.data_ptr()
        launched.append(id(update.param))

    monkeypatch.setattr(adam, "_stage_singletons", lambda _: True)
    monkeypatch.setattr(adam, "_tensors_per_launch", lambda _: 1)
    monkeypatch.setattr(adam, "_launch_fused", launch)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    n = adam._SINGLETONS_PER_COPY
    sizes = [32, 33] * n + [0, 16385, 17]
    ps = [_CudaParameter(torch.ones(size, dtype=torch.bfloat16)) for size in sizes]
    optimizer = adam.AdamWBF16([(f"w.{i}", p) for i, p in enumerate(ps)])
    for step in range(2):
        for i, p in enumerate(ps):
            offset = (i + step) % 2
            p.grad = torch.randn(p.numel() + offset, dtype=p.dtype)[offset:]
        copied.clear()
        launched.clear()
        optimizer.step()
        assert launched == [id(p) for p in ps if p.numel()]
        assert copied == [96 * n, 96 * n, 96 * 2]

    ps[0].grad = torch.ones(2 * sizes[0], dtype=ps[0].dtype)[::2]
    with pytest.raises(ValueError, match="contiguous"):
        optimizer.step()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
