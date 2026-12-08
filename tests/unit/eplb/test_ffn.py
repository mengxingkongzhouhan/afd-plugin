# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The FFN-side EPLB lifecycle: build, register, prepare, step, suppress."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from afd_plugin.eplb import ffn


class FakeController:
    """Records the lifecycle calls a native EPLB controller would receive."""

    def __init__(self, *, register: bool = True) -> None:
        self.calls: list[tuple] = []
        self.state = object()
        self._register = register

    def prepare_load(self) -> None:
        self.calls.append(("prepare_load",))

    def maybe_register_model(self, model, model_config) -> bool:
        self.calls.append(("register", model, model_config))
        return self._register

    def maybe_start_async_loop(self, added: bool) -> None:
        self.calls.append(("start_async_loop", added))

    def prepare_forward(self, model_config, num_unpadded_tokens) -> None:
        self.calls.append(("prepare_forward", model_config, num_unpadded_tokens))

    def step(self, is_dummy: bool = False, is_profile: bool = False) -> None:
        self.calls.append(("step", is_dummy, is_profile))


@pytest.fixture
def config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=True),
        model_config=SimpleNamespace(model="afd-test-model"),
    )


def runtime_with(controller, config, monkeypatch):
    monkeypatch.setattr(ffn, "create_eplb_controller", lambda *_: controller)
    return ffn.FFNEplbRuntime(config, device="npu")


def test_runtime_is_inert_until_a_model_is_registered(config, monkeypatch):
    controller = FakeController()
    runtime = runtime_with(controller, config, monkeypatch)

    assert not runtime.active
    runtime.begin_forward(8)
    runtime.finish_forward()

    assert controller.calls == []
    assert runtime.state is controller.state


def test_prepare_load_builds_the_native_state(config, monkeypatch):
    controller = FakeController()
    runtime = runtime_with(controller, config, monkeypatch)

    runtime.prepare_load()

    assert controller.calls == [("prepare_load",)]


def test_register_adds_the_model_and_starts_the_transfer_loop(config, monkeypatch):
    controller = FakeController()
    runtime = runtime_with(controller, config, monkeypatch)
    model = object()

    runtime.register(model)

    assert runtime.active
    assert controller.calls == [
        ("register", model, config.model_config),
        ("start_async_loop", True),
    ]


def test_register_rejects_a_model_without_the_native_interface(config, monkeypatch):
    controller = FakeController(register=False)
    runtime = runtime_with(controller, config, monkeypatch)

    with pytest.raises(RuntimeError, match="mixture-of-experts interface"):
        runtime.register(object())

    assert not runtime.active
    # A failed registration must not start a transfer loop over an empty state.
    assert ("start_async_loop", True) not in controller.calls


def test_begin_forward_prepares_the_real_token_count(config, monkeypatch):
    controller = FakeController()
    runtime = runtime_with(controller, config, monkeypatch)
    runtime.register(object())
    controller.calls.clear()

    runtime.begin_forward(12)

    assert controller.calls == [
        ("prepare_forward", config.model_config, 12),
    ]


def test_finish_forward_steps_with_the_forward_flags(config, monkeypatch):
    controller = FakeController()
    runtime = runtime_with(controller, config, monkeypatch)
    runtime.register(object())
    controller.calls.clear()

    runtime.finish_forward(is_dummy=True, is_profile=True)

    assert controller.calls == [("step", True, True)]


def _install(monkeypatch, name: str, **attrs) -> None:
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


def test_controller_prefers_the_ascend_wrapper(config, monkeypatch):
    built = []

    class AscendEPLBController:
        def __init__(self, parallel_config, device):
            built.append((parallel_config, device))

    _install(monkeypatch, "vllm_ascend", worker=ModuleType("vllm_ascend.worker"))
    _install(
        monkeypatch,
        "vllm_ascend.worker.v2",
        eplb=ModuleType("vllm_ascend.worker.v2.eplb"),
    )
    _install(
        monkeypatch,
        "vllm_ascend.worker.v2.eplb",
        AscendEPLBController=AscendEPLBController,
    )

    ffn.create_eplb_controller(config, device="npu")

    assert built == [(config.parallel_config, "npu")]


def test_controller_falls_back_to_the_upstream_class(config, monkeypatch):
    built = []

    class EPLBController:
        def __init__(self, parallel_config, device):
            built.append((parallel_config, device))

    monkeypatch.setitem(sys.modules, "vllm_ascend", None)
    _install(monkeypatch, "vllm", v1=ModuleType("vllm.v1"))
    _install(monkeypatch, "vllm.v1.worker", gpu=ModuleType("vllm.v1.worker.gpu"))
    _install(
        monkeypatch,
        "vllm.v1.worker.gpu.eplb_utils",
        EPLBController=EPLBController,
    )

    ffn.create_eplb_controller(config, device="npu")

    assert built == [(config.parallel_config, "npu")]
