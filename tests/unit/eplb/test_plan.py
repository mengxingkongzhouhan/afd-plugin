# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Load-window codec and cross-rank aggregation."""

import pytest

from afd_plugin.eplb.plan import (
    aggregate_windows,
    decode_window,
    encode_window,
)


def test_window_round_trips_expert_counts():
    window = [[1, 2, 3], [4, 5, 6]]

    payload = encode_window(window, num_layers=2, num_logical=3)

    assert decode_window(payload, num_layers=2, num_logical=3) == window


def test_window_payload_rejects_a_truncated_buffer():
    payload = encode_window([[1, 2]], num_layers=1, num_logical=2)

    with pytest.raises(ValueError, match="payload is 8 bytes"):
        decode_window(payload[:-8], num_layers=1, num_logical=2)


@pytest.mark.parametrize(
    ("window", "num_layers", "num_logical", "error"),
    [
        ([[1, 2]], 2, 2, "requires 2 layers"),
        ([[1, 2, 3]], 1, 2, "layer 0 requires 2 experts"),
    ],
    ids=["layer-count", "expert-count"],
)
def test_encode_rejects_a_window_that_does_not_match_the_topology(
    window, num_layers, num_logical, error
):
    with pytest.raises(ValueError, match=error):
        encode_window(window, num_layers=num_layers, num_logical=num_logical)


def test_aggregate_sums_every_attention_rank():
    rank_0 = encode_window([[1, 0], [0, 2]], num_layers=2, num_logical=2)
    rank_1 = encode_window([[0, 3], [4, 0]], num_layers=2, num_logical=2)

    assert aggregate_windows([rank_0, rank_1], num_layers=2, num_logical=2) == [
        [1, 3],
        [4, 2],
    ]
