# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Keep stacked expert tensors on the FFN role for AFD-managed EPLB.

Patch reason: vLLM-Ascend 50d1866ba sets
``use_expert_weight_list = enable_eplb`` in its W4A8/W8A8 fused-MoE methods and,
during ``process_weights_after_loading``, rebuilds every expert as its own
tensor and deletes the stacked ``w13_weight``/``w2_weight`` and their scales
(``w8a8_dynamic.py``, ``w4a8.py``). AFD moves expert rows in place over the
stacked tensors, so a split model has nothing to move.

Patching the method classes instead of one model class covers every model AFD
loads, including the draft/MTP model that is built from its own class.
"""

from __future__ import annotations

from functools import wraps

_MARKER = "_afd_stacked_expert_layout"


def _afd_ffn_eplb_enabled() -> bool:
    """Return whether this process is the AFD FFN role with EPLB enabled."""
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    if config is None:
        return False
    if not getattr(config.parallel_config, "enable_eplb", False):
        return False
    additional = getattr(config, "additional_config", None) or {}
    afd_config = additional.get("afd")
    return isinstance(afd_config, dict) and afd_config.get("role") == "ffn"


def _force_stacked_layout(method_cls: type) -> None:
    original = method_cls.__init__
    if getattr(original, _MARKER, False):
        return

    @wraps(original)
    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if _afd_ffn_eplb_enabled() and hasattr(self, "use_expert_weight_list"):
            self.use_expert_weight_list = False

    setattr(__init__, _MARKER, True)
    method_cls.__init__ = __init__


def apply_eplb_weight_layout_patch() -> None:
    """Force the stacked layout for both supported Ascend MoE schemes."""
    try:
        from vllm_ascend.quantization.methods.w4a8.w4a8 import (
            AscendW4A8DynamicFusedMoEMethod,
        )
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
            AscendW8A8DynamicFusedMoEMethod,
        )
    except ImportError:
        # CPU-only harnesses and partial vLLM-Ascend installs have no expert
        # weights to lay out; the model-level opt-out still covers AFD's own
        # DeepSeek-V4 class.
        return

    for method_cls in (
        AscendW8A8DynamicFusedMoEMethod,
        AscendW4A8DynamicFusedMoEMethod,
    ):
        _force_stacked_layout(method_cls)


__all__ = ["apply_eplb_weight_layout_patch"]
