# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Placement contract: slot ownership, replicas, moves and snapshots."""

import pytest

from afd_plugin.eplb.placement import (
    EplbPlacement,
    initial_placement,
    placement_for_layers,
)

TWO_EXPERTS_TWO_RANKS = [[0, 1, 0, 1], [1, 0, 1, 0]]


def two_layer_placement() -> EplbPlacement:
    return placement_for_layers(TWO_EXPERTS_TWO_RANKS, num_logical_experts=2, ep_size=2)


def test_slot_ownership_follows_the_cam_rank_contract():
    placement = two_layer_placement()

    assert placement.slots_per_rank == 2
    assert placement.slot_range(1) == range(2, 4)
    assert placement.local_experts(0) == ((0, 1), (1, 0))
    assert placement.local_experts(1) == ((0, 1), (1, 0))


def test_logical_experts_report_every_replica_slot():
    placement = two_layer_placement()

    assert placement.logical_to_physical()[0] == ((0, 2), (1, 3))
    assert placement.replica_counts() == ((2, 2), (2, 2))
    assert placement.max_replicas() == 2


@pytest.mark.parametrize(
    ("physical_to_logical", "num_logical", "ep_size", "error"),
    [
        ([[0, 1, 0]], 2, 2, "physical expert count must divide"),
        ([[0, 0, 1, 1]], 3, 1, "does not cover every logical expert"),
        ([[0, 0, 1, 2]], 3, 1, "repeats an expert on FFN rank 0"),
    ],
    ids=["not-divisible", "missing-expert", "duplicate-on-rank"],
)
def test_placement_rejects_invalid_topologies(
    physical_to_logical, num_logical, ep_size, error
):
    with pytest.raises(ValueError, match=error):
        placement_for_layers(
            physical_to_logical, num_logical_experts=num_logical, ep_size=ep_size
        )


def test_snapshot_round_trip_preserves_the_placement():
    placement = two_layer_placement()

    restored = EplbPlacement.decode(placement.encode())

    assert restored == placement
    assert restored.to_snapshot()["target"]["num_redundant_experts"] == 2


def test_snapshot_rejects_a_redundant_count_that_disagrees_with_the_map():
    snapshot = two_layer_placement().to_snapshot()
    snapshot["target"]["num_redundant_experts"] = 0

    with pytest.raises(ValueError, match="invalid slot count"):
        EplbPlacement.from_snapshot(snapshot)


def test_initial_placement_spreads_redundant_copies_across_ranks():
    placement = initial_placement(
        num_layers=1, num_logical_experts=3, num_redundant_experts=3, ep_size=2
    )

    # Ascend's patched initial map, not vLLM's "[0..E-1] + (i % E)": rank 0
    # keeps expert 0 plus two copies, rank 1 keeps 1, 2 plus one copy of 0.
    assert placement.physical_to_logical == ((0, 1, 2, 1, 2, 0),)
    assert placement.slots_per_rank == 3


def test_initial_placement_matches_the_ascend_patched_layout():
    patch_eplb = pytest.importorskip("vllm_ascend.patch.platform.patch_eplb")

    expected = list(patch_eplb._build_distributed_initial_expert_map(10, 6, 4))
    placement = initial_placement(
        num_layers=1, num_logical_experts=10, num_redundant_experts=6, ep_size=4
    )

    assert placement.physical_to_logical == (tuple(expected),)


def test_unchanged_placement_has_no_moves():
    placement = two_layer_placement()

    assert placement.moves_from(placement) == ()


def test_swapped_placement_moves_only_the_swapped_slots():
    before = placement_for_layers([[0, 1, 2, 3]], num_logical_experts=4, ep_size=2)
    after = placement_for_layers([[0, 2, 1, 3]], num_logical_experts=4, ep_size=2)

    moves = after.moves_from(before)

    # Slot 0 and slot 3 keep their expert, so only two cross-rank moves remain.
    assert sorted(moves) == [(0, 1, 1, 0), (1, 0, 0, 1)]


def test_moves_prefer_a_source_on_the_destination_rank():
    before = placement_for_layers([[0, 1, 2, 3]], num_logical_experts=4, ep_size=2)
    after = placement_for_layers([[2, 1, 0, 3]], num_logical_experts=4, ep_size=2)

    moves = after.moves_from(before)

    # Neither expert can be served locally: slot 0 now holds expert 2 (rank 1)
    # and slot 2 holds expert 0 (rank 0).
    assert moves == ((1, 0, 0, 0), (0, 0, 1, 0))
