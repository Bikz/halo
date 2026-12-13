"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.moe.family_specs import GEMMA4
from halo.runtime.consensus import rank_max


@dataclass
class _Gemma4Dispatch:
    indices: torch.Tensor
    empty_receiver: bool = False
    remaining_assignments: int | None = None
    owner_load: list[int] | None = None
    spills: int = 0
    budget: int = 0

    def needs_dense_dispatch(self) -> bool:
        # Every rank decides together. A zero-gradient bank decays Adam momentum, an unused one does not.
        return bool(rank_max([int(self.empty_receiver)])[0])


_active_tokens: ContextVar[_Gemma4Dispatch | None] = ContextVar("gemma4_active_tokens", default=None)


@contextmanager
def gemma4_active_tokens(attention_mask: torch.Tensor) -> Iterator[_Gemma4Dispatch]:
    """Keep the padded layout for attention and routing. Send only real rows to the experts."""
    dispatch = _Gemma4Dispatch(attention_mask.flatten().nonzero(as_tuple=True)[0])
    token = _active_tokens.set(dispatch)
    try:
        yield dispatch
    finally:
        _active_tokens.reset(token)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def _compute_experts(self, tokens, experts, weights, output_dtype, *, recv_counts):
        dispatch = _active_tokens.get()
        if dispatch is not None and dispatch.owner_load is not None and recv_counts is not None:
            dispatch.owner_load.append(sum(recv_counts))
        if dispatch is not None and not tokens.shape[0]:
            dispatch.empty_receiver = True
        elif (
            dispatch is not None
            and dispatch.remaining_assignments is not None
            and recv_counts is not None
            and torch.is_grad_enabled()
            and active_recompute_scope() is None
            and not in_backward_pass()
        ):
            # Distinct packets undercount the products saved by a many-to-one route. Only the local
            # compute can replay independently. Dispatch and combine own collective backward handles.
            assignments = sum(recv_counts)
            if assignments > dispatch.remaining_assignments:
                dispatch.spills += 1
                compute = partial(super()._compute_experts, recv_counts=recv_counts)
                return checkpoint(compute, tokens, experts, weights, output_dtype, use_reentrant=True)
            dispatch.remaining_assignments -= assignments
        return super()._compute_experts(tokens, experts, weights, output_dtype, recv_counts=recv_counts)

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        dispatch = _active_tokens.get()
        active = dispatch.indices if dispatch is not None else None
        # Recompute can run on another thread after the forward context has closed. Replay the row map
        # from this checkpoint invocation so dispatch and combine see the same token order in both passes.
        scope = active_recompute_scope()
        if scope is not None:
            active = scope.slot(self, "gemma4_tokens").setdefault("indices", active)
        tokens = hidden_states
        if active is not None:
            tokens = hidden_states.index_select(0, active)
            top_k_index = top_k_index.index_select(0, active)
            top_k_weights = top_k_weights.index_select(0, active)
        out = self._dispatch_compute_combine(tokens, top_k_index.long(), top_k_weights.float(), tokens.dtype)
        if active is None:
            return out
        return out.new_zeros(hidden_states.shape).index_copy_(0, active, out)
