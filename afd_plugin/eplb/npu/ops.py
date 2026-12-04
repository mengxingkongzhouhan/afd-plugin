# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Graph-stable logical-to-physical routing and logical load recording.

Attention routes on the logical expert ids the model's gate produces, while the
CAM dispatch addresses global physical slots. The mapping must therefore happen
inside the captured Attention graph, against a routing table whose contents can
change between replays. Both requirements are met the same way
``afd_balance_routing_ids_`` handles the profile-only rewrite: a custom op that
mutates ``topk_ids`` in place and reads a persistent device tensor.

The op is a no-op unless AFD EPLB built the table, so callers may invoke it
unconditionally at capture time.
"""

from __future__ import annotations

import torch
from vllm.utils.torch_utils import direct_register_custom_op

OP_NAME = "afd_eplb_route_and_record_"


def route_and_record_(
    topk_ids: torch.Tensor,
    tables: torch.Tensor,
    load: torch.Tensor,
    layer_row: int,
) -> None:
    """Map ``topk_ids`` to physical slots and count the logical ids, in place.

    ``tables`` is ``[layers, ROUTING_TABLE_ROWS, num_logical]`` physical ids;
    token row ``r`` routes through row ``r % ROUTING_TABLE_ROWS`` so the choice
    of replica is stable across replays, matching vLLM-Ascend's routing table.
    ``load`` is ``[layers, num_logical]`` and is accumulated on device; it is
    only read when a rebalance parks the Attention role.
    """
    if topk_ids.numel() == 0:
        return
    if topk_ids.dim() != 2:
        raise ValueError("EPLB routing requires topk_ids of shape [rows, topk]")
    logical = topk_ids.to(torch.int64)
    table = tables[layer_row]
    rows = logical.shape[0]
    row_index = torch.arange(rows, device=logical.device) % table.shape[0]
    physical = table[row_index[:, None], logical]
    # ``bincount`` lowers to a host-side scalar read on NPU and aborts ACL graph
    # capture, so accumulate with a device-side scatter add instead.
    ones = torch.ones(logical.numel(), dtype=load.dtype, device=logical.device)
    load[layer_row].scatter_add_(0, logical.reshape(-1), ones)
    topk_ids.copy_(physical.to(topk_ids.dtype))


def _route_and_record_fake(
    topk_ids: torch.Tensor,
    tables: torch.Tensor,
    load: torch.Tensor,
    layer_row: int,
) -> None:
    return None


direct_register_custom_op(
    op_name=OP_NAME,
    op_func=route_and_record_,
    mutates_args=["topk_ids", "load"],
    fake_impl=_route_and_record_fake,
)


__all__ = ["OP_NAME", "route_and_record_"]
