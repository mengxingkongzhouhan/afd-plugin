# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Dynamic expert-parallel load balancing (EPLB) for the AFD FFN role.

EPLB runs where the gate runs. With ``compute_gate_on_attention=false`` the FFN
role computes the routing, owns every expert weight and runs its own
expert-parallel group, so a rebalance is a single-process concern there: the
Attention role never learns that a placement changed.

The policy, the load recording on the router device tensor, the routing table
and the in-place weight move stay native vLLM-Ascend code. This package only
supplies the lifecycle a model runner would otherwise provide, because AFD's
FFN role is its own connector-driven worker.
"""

from afd_plugin.eplb.ffn import FFNEplbRuntime, create_eplb_controller

__all__ = ["FFNEplbRuntime", "create_eplb_controller"]
