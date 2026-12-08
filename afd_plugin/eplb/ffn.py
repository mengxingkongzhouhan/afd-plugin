# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""FFN-side EPLB lifecycle for the synchronous CAMP2P deployment.

vLLM drives EPLB from ``GPUModelRunner``: the runner builds an
``EPLBController``, registers every mixture-of-experts model after the weights
are loaded, prepares the per-step load bookkeeping and steps the state once per
forward. AFD's FFN role is a connector-driven worker with its own model runner,
so nothing provides that lifecycle and the native state is never built.

That is the whole gap this module fills. Everything that makes a rebalance
correct is already native and already keyed off the FFN role's own
expert-parallel group:

* the router records per-layer expert load into a device tensor while it
  routes, so no host read happens inside a captured graph;
* ``EplbState`` collects the load window, runs the configured policy and moves
  expert rows between the physical slots in place, so the captured FFN graph
  keeps replaying against the same addresses;
* the routing table and the physical-to-logical maps are device tensors the
  router reads on every replay, so the new placement takes effect without a
  recapture.

The Attention role is not involved at any point: it ships activations, receives
the combined output, and holds no expert state.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig, VllmConfig

logger = logging.getLogger(__name__)


def create_eplb_controller(vllm_config: VllmConfig, device: torch.device) -> Any:
    """Return the EPLB controller this vLLM-Ascend revision exposes.

    Ascend wraps the upstream controller to add its communicator, policy and
    load-collection phase. Older drops do not export that wrapper, and the
    Ascend patches then own the communicator choice inside the upstream class,
    so the fallback keeps the same lifecycle with the upstream state.
    """
    parallel_config = vllm_config.parallel_config
    try:
        from vllm_ascend.worker.v2.eplb import AscendEPLBController
    except ImportError:  # pragma: no cover - older vLLM-Ascend
        from vllm.v1.worker.gpu.eplb_utils import EPLBController

        logger.info(
            "EPLB: this vLLM-Ascend exposes no Ascend controller; "
            "using the upstream EPLB controller",
        )
        return EPLBController(parallel_config, device)
    return AscendEPLBController(parallel_config, device)


class FFNEplbRuntime:
    """Own the native EPLB state for the FFN role's routed experts.

    One runtime per FFN worker. It is inert until a model is registered, so
    callers may keep the hooks unconditional: a role without routed experts, a
    disabled flag or a partial test harness simply never builds native state.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.model_config: ModelConfig = vllm_config.model_config
        self.controller = create_eplb_controller(vllm_config, device)
        self._models = 0

    @property
    def active(self) -> bool:
        """Whether a model is registered and native state exists."""
        return self._models > 0

    @property
    def state(self) -> Any:
        """The native EPLB state, for diagnostics and tests."""
        return getattr(self.controller, "state", None)

    def prepare_load(self) -> None:
        """Build the native state before any expert weight is materialized.

        The controller reserves the load window, the physical/logical maps and
        the transfer buffer here, and the model registers its weight views once
        the loader has finished quantizing them.
        """
        self.controller.prepare_load()

    def register(self, model: torch.nn.Module) -> None:
        """Register the FFN model's routed experts with the native state."""
        added = bool(
            self.controller.maybe_register_model(model, self.model_config),
        )
        if not added:
            raise RuntimeError(
                "FFN EPLB could not register the routed experts: the FFN model "
                "must expose the native mixture-of-experts interface "
                "(moe_layers/expert_weights) for its role-local layers",
            )
        self._models += 1
        start_loop = getattr(self.controller, "maybe_start_async_loop", None)
        if start_loop is not None:
            # The async loop owns the transfer thread when EPLB is configured
            # for it; the synchronous path ignores this.
            start_loop(True)

    def begin_forward(self, num_unpadded_tokens: int) -> None:
        """Publish this step's real token count before the FFN forward runs.

        The router reads the prepared scalar from the device to scale the load
        it records, and a captured graph reads the live value on every replay,
        so this must run outside the capture region but before the launch.
        """
        if not self.active:
            return
        self.controller.prepare_forward(
            self.model_config,
            int(num_unpadded_tokens),
        )

    def finish_forward(
        self,
        *,
        is_dummy: bool = False,
        is_profile: bool = False,
    ) -> None:
        """Step the native state after the FFN forward completed.

        A step folds the recorded load into the window and, when the configured
        interval elapsed, collects the window across the FFN expert-parallel
        group, plans a placement and moves the expert rows in place.
        """
        if not self.active:
            return
        self.controller.step(is_dummy=is_dummy, is_profile=is_profile)
