# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Ascend-side EPLB runtime: Attention recorder and FFN weight mover.

The two roles share one placement and one control epoch; neither ever runs a
collective with the other role, so the existing CAM data path and captured
graphs are untouched:

* Attention records logical expert load where routing happens, parks at an
  engine-step boundary, and installs the next routing table only after every
  FFN rank reports the weights moved.
* FFN moves expert rows in place over its own expert-parallel group, so the
  captured FFN graph keeps replaying against the same addresses.

Only the placement and control modules are unit-tested on CPU; everything in
this module needs an Ascend device and is validated on hardware.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch

from afd_plugin.eplb.control import EplbControl
from afd_plugin.eplb.placement import EplbPlacement, initial_placement
from afd_plugin.eplb.plan import aggregate_windows, encode_window, plan_placement

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig

    from afd_plugin.model_executor.ffn.npu.expert_weights import (
        QuantizedExpertWeights,
    )

ROUTING_TABLE_ROWS = 1024


def _empty_like(tensor: torch.Tensor) -> torch.Tensor:
    """Allocate a receive row buffer that keeps the source storage format.

    Ascend keeps expert weights in FRACTAL_NZ for the fused operators, and
    ``torch.empty_like`` silently converts an internal format back to ND. The
    native helper does the NPU-aware allocation; fall back when it is absent.
    """
    try:
        from vllm_ascend.ops.fused_moe.routed_experts import (
            _empty_like_preserving_npu_format,
        )
    except ImportError:  # pragma: no cover - older vLLM-Ascend
        return torch.empty_like(tensor)
    return _empty_like_preserving_npu_format(tensor)


def build_gloo_communicator(
    cpu_group: object,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    expert_buffer: Sequence[torch.Tensor],
) -> object:
    """Create the CPU-staged Ascend EPLB communicator.

    Gloo is the default on Ascend when HIXL is unavailable: it needs no device
    buffer reservation, handles NZ repacking in ``execute`` and works for the
    FFN-only group AFD already owns.
    """
    from vllm_ascend.distributed.eplb.eplb_communicator import (
        AscendGlooEplbCommunicator,
    )

    return AscendGlooEplbCommunicator(
        cpu_group=cpu_group,
        expert_buffer=list(expert_buffer),
        all_expert_weights=[list(layer) for layer in expert_weights],
    )


def _num_logical_experts(vllm_config: VllmConfig) -> int:
    hf_config = vllm_config.model_config.hf_config
    if hasattr(hf_config, "n_routed_experts"):
        return int(hf_config.n_routed_experts)
    raise ValueError("EPLB requires a model config with n_routed_experts")


def _num_layers(vllm_config: VllmConfig) -> int:
    return len(vllm_config.model_config.hf_config.layer_types)


def routing_tables(
    placement: EplbPlacement, *, num_logical: int, device: torch.device
) -> torch.Tensor:
    """Build ``[layers, ROUTING_TABLE_ROWS, logical]`` physical ids for routing.

    This mirrors vLLM-Ascend's replica routing table (Knuth-hashed token row
    mod replica count), flattened per layer so a single frozen tensor can be
    updated in place when a plan is applied.
    """
    from vllm_ascend.distributed.eplb.tensor_ops import (
        build_expert_replica_routing_table,
    )

    logical_to_physical = placement.logical_to_physical()
    replica_counts = placement.replica_counts()
    per_layer = []
    for layer_idx in range(placement.num_layers):
        counts = torch.tensor(replica_counts[layer_idx], dtype=torch.int64)
        padded = torch.full(
            (num_logical, placement.max_replicas()), -1, dtype=torch.int64
        )
        for expert, slots in enumerate(logical_to_physical[layer_idx]):
            padded[expert, : len(slots)] = torch.tensor(slots, dtype=torch.int64)
        per_layer.append(build_expert_replica_routing_table(padded, counts, ep_rank=0))
    return torch.stack(per_layer).to(device=device, dtype=torch.int32)


class AttentionEplbRuntime:
    """Record logical load, park on request and install the next table."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        control: EplbControl,
        *,
        rank: int,
        attn_size: int,
        ffn_size: int,
        layer_ids: Sequence[int],
        device: torch.device,
        step_interval: int,
    ) -> None:
        if step_interval <= 0:
            raise ValueError("EPLB step_interval must be positive")
        self.control = control
        self.rank = rank
        self.attn_size = attn_size
        self.ffn_size = ffn_size
        self.layer_ids = tuple(layer_ids)
        self._rows = {layer: index for index, layer in enumerate(self.layer_ids)}
        self.device = device
        self.step_interval = step_interval
        self.num_logical = _num_logical_experts(vllm_config)
        self.placement = initial_placement(
            num_layers=len(self.layer_ids),
            num_logical_experts=self.num_logical,
            num_redundant_experts=(
                vllm_config.parallel_config.eplb_config.num_redundant_experts
            ),
            ep_size=ffn_size,
        )
        self.tables = routing_tables(
            self.placement, num_logical=self.num_logical, device=device
        )
        # [layer, logical] logical-expert counts since the previous window.
        self.load = torch.zeros(
            (len(self.layer_ids), self.num_logical), dtype=torch.int32, device=device
        )
        self._applied_epoch = 0
        self._steps = 0

    def note_step(self) -> None:
        """Park on a deterministic local step count, not on a propagated key.

        Every Attention rank counts its own steps and stops on the same index,
        so one CAM round is never split by a rank that noticed the round one
        step earlier and stopped dispatching while its peers were still inside
        the collective. The Store only exchanges the load window and the plan.
        """
        self._steps += 1
        if self._steps % self.step_interval:
            return
        self._rebalance(self._applied_epoch + 1)

    @contextmanager
    def step(self) -> Iterator[None]:
        self.note_step()
        yield

    def row_for(self, layer_idx: int) -> int:
        """Return the table row that owns ``layer_idx``."""
        try:
            return self._rows[layer_idx]
        except KeyError:
            raise ValueError(
                f"EPLB does not track model layer {layer_idx}; "
                "Attention routed an expert layer the FFN role does not own"
            ) from None

    def _rebalance(self, epoch: int) -> None:
        window = self.load.cpu().tolist()
        self.load.zero_()
        self.control.publish_window(
            epoch,
            self.rank,
            encode_window(
                window, num_layers=len(self.layer_ids), num_logical=self.num_logical
            ),
        )
        self.control.publish_parked(epoch, self.rank)
        if self.rank == 0:
            # Announce the round for the FFN role only; Attention ranks already
            # parked on their own step count.
            self.control.request(epoch)
            attn_ranks = range(self.attn_size)
            # Every rank parks on the same step, so this is an assertion against
            # a rank that fell out of lockstep rather than a long wait.
            self.control.wait_parked(epoch, attn_ranks)
            payloads = [self.control.read_window(epoch, peer) for peer in attn_ranks]
            aggregate = aggregate_windows(
                payloads, num_layers=len(self.layer_ids), num_logical=self.num_logical
            )
            plan = plan_placement(
                load_window=aggregate,
                previous=self.placement,
            )
            self.control.publish_plan(epoch, plan.encode())
        plan = EplbPlacement.decode(self.control.wait_plan(epoch))
        # The weights on every FFN rank must already match the new placement
        # before a single token is routed with it.
        self.control.wait_applied(
            epoch, range(self.attn_size, self.attn_size + self.ffn_size)
        )
        self._install(plan)
        self.placement = plan
        self._applied_epoch = epoch

    def _install(self, plan: EplbPlacement) -> None:
        if plan.num_layers != len(self.layer_ids):
            raise ValueError("EPLB plan does not match the Attention layer table")
        new_tables = routing_tables(
            plan, num_logical=self.num_logical, device=self.device
        )
        if new_tables.shape != self.tables.shape:
            raise ValueError("EPLB routing table changed shape; recapture is required")
        self.tables.copy_(new_tables)


class FFNEplbRuntime:
    """Apply the published placement to the resident expert weights."""

    def __init__(
        self,
        control: EplbControl,
        *,
        rank: int,
        attn_size: int,
        ffn_size: int,
        weights: Sequence[QuantizedExpertWeights],
        num_logical_experts: int,
        num_redundant_experts: int,
        ep_group: object,
        cpu_group: object,
        session: object,
        expert_views: Sequence[Sequence[torch.Tensor]] | None = None,
        drain_timeout_s: float = 30.0,
    ) -> None:
        if not weights:
            raise ValueError("EPLB requires at least one routed MoE layer")
        if expert_views is not None and len(expert_views) != len(weights):
            raise ValueError(
                "EPLB expert views do not cover every routed layer: "
                f"{len(expert_views)} views for {len(weights)} weight layers",
            )
        self.control = control
        self.rank = rank
        self.attn_size = attn_size
        self.ffn_size = ffn_size
        # Sort by model layer id: the Attention tables are indexed by the FFN
        # layer list, which the connector publishes sorted, and target-then-draft
        # construction order is not guaranteed to match it.
        self.weights = tuple(sorted(weights, key=lambda layer: layer.layer_idx))
        # Native per-layer views, when the model exposed them. They include the
        # MC2 fused scales that the GMM does not read but the FUSED_MC2 path
        # does, so moving them keeps both views of one expert consistent.
        self._expert_views = (
            tuple(tuple(layer) for layer in expert_views)
            if expert_views is not None
            else None
        )
        self.ep_group = ep_group
        self.session = session
        self.drain_timeout_s = drain_timeout_s
        self.placement = initial_placement(
            num_layers=len(self.weights),
            num_logical_experts=num_logical_experts,
            num_redundant_experts=num_redundant_experts,
            ep_size=ffn_size,
        )
        self._local_experts = self.weights[0].w13.shape[0]
        self._buffer = [_empty_like(tensor) for tensor in self._weight_tensors(0)]
        self.communicator = build_gloo_communicator(
            cpu_group,
            [self._weight_tensors(index) for index in range(len(self.weights))],
            self._buffer,
        )
        self._applied_epoch = 0

    def _weight_tensors(self, layer: int) -> list[torch.Tensor]:
        if self._expert_views is not None:
            return list(self._expert_views[layer])
        weights = self.weights[layer]
        tensors = [weights.w13, weights.w2, weights.w13_scale, weights.w2_scale]
        for optional in (weights.w13_bias, weights.w2_bias):
            if optional is not None:
                tensors.append(optional)
        return tensors

    def note_step(self) -> None:
        epoch = self.control.requested_epoch()
        if epoch is None or epoch <= self._applied_epoch:
            return
        self._apply(epoch)

    def _apply(self, epoch: int) -> None:
        plan = EplbPlacement.decode(self.control.wait_plan(epoch))
        if plan.slots_per_rank != self._local_experts:
            raise ValueError(
                "EPLB plan changes the local expert count; the pull window and "
                "captured graph cannot be rebuilt at runtime",
            )
        if self.session is not None and getattr(
            self.session, "pull_has_active_source", None
        ):
            deadline = time.monotonic() + self.drain_timeout_s
            while self.session.pull_has_active_source():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "EPLB could not drain the pull window before moving experts"
                    )
                time.sleep(0.001)
            torch.npu.synchronize()
        from vllm.distributed.eplb.rebalance_execute import (
            rearrange_expert_weights_inplace,
        )

        old_map = torch.tensor(
            [list(row) for row in self.placement.physical_to_logical],
            dtype=torch.int64,
            device="cpu",
        )
        new_map = torch.tensor(
            [list(row) for row in plan.physical_to_logical],
            dtype=torch.int64,
            device="cpu",
        )
        expert_weights = [
            self._weight_tensors(layer) for layer in range(len(self.weights))
        ]
        rearrange_expert_weights_inplace(
            old_global_expert_indices=old_map,
            new_global_expert_indices=new_map,
            expert_weights=expert_weights,
            expert_buffer=self._buffer,
            ep_group=self.ep_group,
            communicator=self.communicator,
        )
        self.placement = plan
        self._applied_epoch = epoch
        self.control.publish_applied(epoch, self.rank)


__all__ = [
    "AttentionEplbRuntime",
    "FFNEplbRuntime",
    "ROUTING_TABLE_ROWS",
    "routing_tables",
]
