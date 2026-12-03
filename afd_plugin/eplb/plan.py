# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Load-window encoding and placement planning for AFD EPLB.

AFD records *logical* expert load on Attention, where routing happens, instead
of the global physical load vLLM records in its router. The policy consumes
exactly that logical layout, so no physical-to-logical conversion is needed
here.

Only :func:`plan_placement` needs torch/vLLM; the byte codec and the window
aggregation are CPU-only.
"""

from __future__ import annotations

import sys
from array import array

from afd_plugin.eplb.placement import EplbPlacement, placement_for_layers

WINDOW_ITEM_BYTES = 8  # int64 per (layer, logical expert)


def encode_window(
    window: list[list[int]], *, num_layers: int, num_logical: int
) -> bytes:
    """Serialize one rank's logical load window as flat little-endian int64."""
    if len(window) != num_layers:
        raise ValueError(f"load window requires {num_layers} layers, got {len(window)}")
    flat: list[int] = []
    for layer_idx, row in enumerate(window):
        if len(row) != num_logical:
            raise ValueError(
                f"load window layer {layer_idx} requires {num_logical} experts, "
                f"got {len(row)}",
            )
        flat.extend(int(value) for value in row)
    payload = array("q", flat)
    if sys.byteorder != "little":  # pragma: no cover - Ascend hosts are little endian
        payload.byteswap()
    return payload.tobytes()


def decode_window(
    payload: bytes, *, num_layers: int, num_logical: int
) -> list[list[int]]:
    expected = num_layers * num_logical * WINDOW_ITEM_BYTES
    if len(payload) != expected:
        raise ValueError(
            f"load window payload is {len(payload)} bytes, expected {expected}"
        )
    values = array("q")
    values.frombytes(payload)
    if sys.byteorder != "little":  # pragma: no cover
        values.byteswap()
    return [
        list(values[layer * num_logical : (layer + 1) * num_logical])
        for layer in range(num_layers)
    ]


def aggregate_windows(
    payloads: list[bytes], *, num_layers: int, num_logical: int
) -> list[list[int]]:
    """Sum per-rank windows element-wise; every rank covers the same shape."""
    total = [[0] * num_logical for _ in range(num_layers)]
    for payload in payloads:
        for layer_idx, row in enumerate(
            decode_window(payload, num_layers=num_layers, num_logical=num_logical)
        ):
            target = total[layer_idx]
            for expert, value in enumerate(row):
                target[expert] += value
    return total


def plan_placement(
    *,
    load_window: list[list[int]],
    previous: EplbPlacement,
    num_groups: int = 1,
    num_nodes: int = 1,
) -> EplbPlacement:
    """Return the next placement for ``previous`` from the logical load window.

    Delegates to vLLM's policy so AFD does not fork the balancing algorithm;
    ``previous`` is passed as the old map so experts that stay on the same rank
    keep their slot and no bytes move for them. Both the ``EplbStats`` policy
    entry point and the older ``rebalance_experts(weight, ...)`` signature are
    accepted, because AFD targets a pinned tag and is often built against a
    newer vLLM.
    """
    import torch
    from vllm.distributed.eplb.policy.default import DefaultEplbPolicy

    num_layers = previous.num_layers
    num_logical = previous.num_logical_experts
    if len(load_window) != num_layers:
        raise ValueError(
            f"load window requires {num_layers} layers, got {len(load_window)}"
        )
    for layer_idx, row in enumerate(load_window):
        if len(row) != num_logical:
            raise ValueError(
                f"load window layer {layer_idx} requires {num_logical} experts"
            )
    weight = torch.tensor(load_window, dtype=torch.int64)
    old_map = torch.tensor(
        [list(row) for row in previous.physical_to_logical], dtype=torch.int64
    )
    policy = DefaultEplbPolicy()
    result = _run_policy(policy, weight, old_map, previous, num_groups, num_nodes)
    physical_to_logical = result[0] if isinstance(result, tuple) else result
    rows = physical_to_logical.to(torch.int64).cpu().tolist()
    return placement_for_layers(
        rows, num_logical_experts=num_logical, ep_size=previous.ep_size
    )


def _run_policy(
    policy: object,
    weight: object,
    old_map: object,
    previous: EplbPlacement,
    num_groups: int,
    num_nodes: int,
) -> object:
    """Call the policy through whichever entry point this vLLM exposes."""
    try:
        from vllm.distributed.eplb import policy as eplb_policy
    except ImportError:  # pragma: no cover - older vLLM
        eplb_policy = None
    stats_type = (
        None if eplb_policy is None else getattr(eplb_policy, "EplbStats", None)
    )
    if stats_type is not None:
        stats = stats_type(
            global_expert_load_window=weight,
            num_replicas=previous.num_physical_experts,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_gpus=previous.ep_size,
        )
        try:
            return policy.rebalance_experts(stats, old_map)
        except AssertionError:
            # ``num_groups`` must divide the expert count; AFD models may expose
            # a grouping the topology cannot honour, and the flat policy is
            # still correct, losing only group affinity.
            if num_groups == 1:
                raise
            stats = stats_type(
                global_expert_load_window=weight,
                num_replicas=previous.num_physical_experts,
                num_groups=1,
                num_nodes=1,
                num_gpus=previous.ep_size,
            )
            return policy.rebalance_experts(stats, old_map)
    # vLLM 0.34 (the pinned target) exposes this classmethod on the policy:
    # rebalance_experts(weight, num_replicas, num_groups, num_nodes, num_ranks,
    # old_global_expert_indices=None). Passing the old map lets the policy keep
    # experts on their current slot when they do not have to move.
    return policy.rebalance_experts(  # type: ignore[attr-defined]
        weight,
        previous.num_physical_experts,
        num_groups,
        num_nodes,
        previous.ep_size,
        old_global_expert_indices=old_map,
    )


__all__ = [
    "aggregate_windows",
    "decode_window",
    "encode_window",
    "plan_placement",
]
