# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Dynamic expert-parallel load balancing (EPLB) for AFD.

The package is split along the same seam as the runtime:

``placement``  what every rank must agree on (CPU-only),
``plan``       load-window codec and the vLLM policy call,
``control``    the Store protocol that keeps the two roles in step,
``npu``        the device-side recorder, routing table and weight mover.

Only the first three modules are importable without torch or vLLM.
"""

from afd_plugin.eplb.control import EplbControl
from afd_plugin.eplb.placement import EplbPlacement, initial_placement
from afd_plugin.eplb.plan import aggregate_windows, decode_window, encode_window

__all__ = [
    "EplbControl",
    "EplbPlacement",
    "aggregate_windows",
    "decode_window",
    "encode_window",
    "initial_placement",
]
