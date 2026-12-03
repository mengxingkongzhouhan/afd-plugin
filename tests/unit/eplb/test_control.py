# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""The EPLB control plane: announcement, parking, plan and apply barriers."""

import pytest

from afd_plugin.eplb.control import EplbControl
from tests.unit.fakes.async_cam_startup import MemoryStore


def control(**kwargs) -> EplbControl:
    return EplbControl(store=MemoryStore(), prefix="eplb/test", **kwargs)


def test_no_round_is_pending_before_the_leader_requests_one():
    assert control().requested_epoch() is None


def test_request_round_trips_the_announced_epoch():
    channel = control()

    channel.request(3)

    assert channel.requested_epoch() == 3


def test_wait_plan_returns_the_published_placement():
    channel = control()
    channel.publish_plan(2, b"placement")

    assert channel.wait_plan(2) == b"placement"


def test_wait_plan_times_out_when_the_ffn_role_stops():
    channel = control(timeout_s=0.05, poll_s=0.005)

    with pytest.raises(TimeoutError, match="plan for epoch 1 timed out"):
        channel.wait_plan(1)


def test_wait_parked_requires_every_attention_rank():
    channel = control()
    channel.publish_parked(1, 0)
    channel.publish_parked(1, 1)

    channel.wait_parked(1, range(2))

    with pytest.raises(TimeoutError, match="park for epoch 1"):
        control(timeout_s=0.05, poll_s=0.005).wait_parked(1, range(3))


def test_parked_keys_are_epoch_scoped():
    channel = control()
    channel.publish_parked(1, 0)

    with pytest.raises(TimeoutError, match="park for epoch 2"):
        EplbControl(
            store=channel.store, prefix="eplb/test", timeout_s=0.05, poll_s=0.005
        ).wait_parked(2, range(1))


def test_wait_applied_requires_every_ffn_rank():
    channel = control()
    channel.publish_applied(4, 0)

    with pytest.raises(TimeoutError, match="apply epoch 4"):
        EplbControl(
            store=channel.store, prefix="eplb/test", timeout_s=0.05, poll_s=0.005
        ).wait_applied(4, range(2))
