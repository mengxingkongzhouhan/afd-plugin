# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Layer-wise EPLB placement: physical slots, replicas and snapshots.

A placement is the only state the Attention and FFN roles must agree on. It is
expressed exactly the way the CAM operators already address experts: global
physical slot ``p`` lives on FFN rank ``p // slots_per_rank`` and holds logical
expert ``physical_to_logical[layer][p]``. AFD never changes ``slots_per_rank``,
so the CAM dispatch, the pull window and the captured graphs stay valid across
rebalances; only the contents of each slot move.

This module is CPU-only and has no torch/vLLM dependency so that the placement
contract can be reviewed and unit-tested without a device.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

SNAPSHOT_VERSION = 1


def _require_positive(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass(frozen=True)
class EplbPlacement:
    """One placement for every MoE layer of one AFD FFN world.

    ``physical_to_logical[layer][slot]`` is the logical expert resident in
    global physical slot ``slot``. Global slot ``p`` belongs to FFN rank
    ``p // slots_per_rank``, which is the routing contract of the CAM
    dispatch operator.
    """

    physical_to_logical: tuple[tuple[int, ...], ...]
    num_logical_experts: int
    ep_size: int

    def __post_init__(self) -> None:
        _require_positive(self.num_logical_experts, "num_logical_experts")
        _require_positive(self.ep_size, "ep_size")
        if not self.physical_to_logical:
            raise ValueError("EPLB placement requires at least one MoE layer")
        num_physical = len(self.physical_to_logical[0])
        if num_physical % self.ep_size:
            raise ValueError(
                "physical expert count must divide by the FFN world size: "
                f"{num_physical} % {self.ep_size}",
            )
        if num_physical < self.num_logical_experts:
            raise ValueError(
                "physical expert count must cover every logical expert: "
                f"{num_physical} < {self.num_logical_experts}",
            )
        expected = set(range(self.num_logical_experts))
        slots_per_rank = num_physical // self.ep_size
        for layer_idx, row in enumerate(self.physical_to_logical):
            if len(row) != num_physical:
                raise ValueError(
                    f"EPLB layer {layer_idx} has {len(row)} slots, expected "
                    f"{num_physical}",
                )
            if set(row) != expected:
                raise ValueError(
                    f"EPLB layer {layer_idx} does not cover every logical expert "
                    "exactly at least once",
                )
            if any(type(expert) is not int for expert in row):
                raise ValueError(f"EPLB layer {layer_idx} requires integer experts")
            for rank in range(self.ep_size):
                start = rank * slots_per_rank
                owned = row[start : start + slots_per_rank]
                if len(set(owned)) != len(owned):
                    raise ValueError(
                        f"EPLB layer {layer_idx} repeats an expert on FFN rank "
                        f"{rank}; a rank cannot hold two copies of one expert",
                    )

    @property
    def num_layers(self) -> int:
        return len(self.physical_to_logical)

    @property
    def num_physical_experts(self) -> int:
        return len(self.physical_to_logical[0])

    @property
    def num_redundant_experts(self) -> int:
        return self.num_physical_experts - self.num_logical_experts

    @property
    def slots_per_rank(self) -> int:
        return self.num_physical_experts // self.ep_size

    def slot_range(self, rank: int) -> range:
        start = rank * self.slots_per_rank
        return range(start, start + self.slots_per_rank)

    def local_experts(self, rank: int) -> tuple[tuple[int, ...], ...]:
        """Return the logical experts each layer holds on ``rank``, in slot order."""
        slots = self.slot_range(rank)
        return tuple(
            tuple(row[slot] for slot in slots) for row in self.physical_to_logical
        )

    def logical_to_physical(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Return ``[layer][logical] -> physical slots`` sorted by slot."""
        replicas: list[list[list[int]]] = [
            [[] for _ in range(self.num_logical_experts)]
            for _ in range(self.num_layers)
        ]
        for layer_idx, row in enumerate(self.physical_to_logical):
            for slot, expert in enumerate(row):
                replicas[layer_idx][expert].append(slot)
        return tuple(tuple(tuple(slots) for slots in layer) for layer in replicas)

    def replica_counts(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(len(slots) for slots in layer) for layer in self.logical_to_physical()
        )

    def max_replicas(self) -> int:
        return max(max(row) for row in self.replica_counts())

    def moves_from(
        self, previous: EplbPlacement
    ) -> tuple[tuple[int, int, int, int], ...]:
        """Return ``(src_rank, src_slot, dst_rank, dst_slot)`` cross-rank moves.

        Same-slot and same-rank relocations are reported as moves too; callers
        use this for diagnostics and capacity accounting, not for the transfer
        itself (vLLM's rearrange plan is authoritative there).
        """
        self._require_compatible(previous)
        moves: list[tuple[int, int, int, int]] = []
        slots = self.slots_per_rank
        for layer_idx in range(self.num_layers):
            available: dict[int, list[int]] = {}
            for slot, expert in enumerate(previous.physical_to_logical[layer_idx]):
                available.setdefault(expert, []).append(slot)
            for slot, expert in enumerate(self.physical_to_logical[layer_idx]):
                sources = available[expert]
                source = self._pick_source(sources, slot)
                sources.remove(source)
                if source != slot:
                    moves.append(
                        (source // slots, source % slots, slot // slots, slot % slots)
                    )
        return tuple(moves)

    def _pick_source(self, sources: list[int], destination: int) -> int:
        """Prefer the cheapest move: same slot, then same rank, then any copy."""
        if destination in sources:
            return destination
        slots = self.slots_per_rank
        destination_rank = destination // slots
        for source in sources:
            if source // slots == destination_rank:
                return source
        return sources[0]

    def _require_compatible(self, other: EplbPlacement) -> None:
        if (
            self.ep_size != other.ep_size
            or self.num_logical_experts != other.num_logical_experts
            or self.num_layers != other.num_layers
        ):
            raise ValueError("EPLB placements describe different topologies")

    def to_snapshot(self) -> dict[str, Any]:
        """Return the placement in the vLLM-Ascend snapshot schema."""
        return {
            "version": SNAPSHOT_VERSION,
            "ep_size": self.ep_size,
            "target": {
                "num_logical_experts": self.num_logical_experts,
                "num_redundant_experts": self.num_redundant_experts,
                "physical_to_logical_map": [
                    list(row) for row in self.physical_to_logical
                ],
            },
        }

    @classmethod
    def from_snapshot(cls, snapshot: Any) -> EplbPlacement:
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("version") != SNAPSHOT_VERSION
        ):
            raise ValueError("unsupported EPLB placement snapshot")
        target = snapshot.get("target")
        if not isinstance(target, dict):
            raise ValueError("EPLB placement snapshot requires a target entry")
        keys = {
            "num_logical_experts",
            "num_redundant_experts",
            "physical_to_logical_map",
        }
        if set(target) != keys:
            raise ValueError(f"EPLB target entry must contain exactly {sorted(keys)}")
        mapping = target["physical_to_logical_map"]
        if not isinstance(mapping, list) or not mapping:
            raise ValueError("EPLB physical_to_logical_map must be a non-empty list")
        num_logical = _require_positive(
            target["num_logical_experts"], "num_logical_experts"
        )
        num_redundant = target["num_redundant_experts"]
        if type(num_redundant) is not int or num_redundant < 0:
            raise ValueError("num_redundant_experts must be a non-negative integer")
        for row in mapping:
            if not isinstance(row, list) or len(row) != num_logical + num_redundant:
                raise ValueError("EPLB physical map has an invalid slot count")
        return cls(
            physical_to_logical=tuple(tuple(int(e) for e in row) for row in mapping),
            num_logical_experts=num_logical,
            ep_size=_require_positive(snapshot["ep_size"], "ep_size"),
        )

    def encode(self) -> bytes:
        """Serialize for the EPLB control plane (JSON keeps Store dumps readable)."""
        return json.dumps(self.to_snapshot(), separators=(",", ":")).encode()

    @classmethod
    def decode(cls, payload: bytes | str) -> EplbPlacement:
        return cls.from_snapshot(json.loads(payload))


def initial_placement(
    *,
    num_layers: int,
    num_logical_experts: int,
    num_redundant_experts: int,
    ep_size: int,
) -> EplbPlacement:
    """Return the layout the Ascend EPLB loader installs at startup.

    vLLM-Ascend patches the upstream ``[0..E-1] + (i % E)`` map so redundant
    copies are spread round-robin over the EP ranks
    (``vllm_ascend/patch/platform/patch_eplb.py::
    _build_distributed_initial_expert_map``). AFD must start from the same map:
    the first rebalance diffs against it, and a different starting point would
    make the weight move apply the wrong bytes.
    """
    _require_positive(num_layers, "num_layers")
    _require_positive(num_logical_experts, "num_logical_experts")
    _require_positive(ep_size, "ep_size")
    if num_redundant_experts < 0:
        raise ValueError("num_redundant_experts must be non-negative")
    num_physical = num_logical_experts + num_redundant_experts
    if num_physical % ep_size:
        raise ValueError(
            "logical plus redundant experts must divide by the FFN world size",
        )
    if num_physical < num_logical_experts:
        raise ValueError("physical experts must cover every logical expert")

    slots_per_rank = num_physical // ep_size
    row: list[int] = []
    primary_begin = 0
    for rank in range(ep_size):
        redundant = num_redundant_experts // ep_size + (
            1 if rank < num_redundant_experts % ep_size else 0
        )
        primary_end = primary_begin + slots_per_rank - redundant
        row.extend(range(primary_begin, primary_end))
        row.extend(
            (primary_end + index) % num_logical_experts for index in range(redundant)
        )
        primary_begin = primary_end
    return EplbPlacement(
        physical_to_logical=tuple(tuple(row) for _ in range(num_layers)),
        num_logical_experts=num_logical_experts,
        ep_size=ep_size,
    )


def placement_for_layers(
    rows: Sequence[Sequence[int]], *, num_logical_experts: int, ep_size: int
) -> EplbPlacement:
    return EplbPlacement(
        physical_to_logical=tuple(tuple(int(expert) for expert in row) for row in rows),
        num_logical_experts=num_logical_experts,
        ep_size=ep_size,
    )


__all__ = [
    "EplbPlacement",
    "SNAPSHOT_VERSION",
    "initial_placement",
    "placement_for_layers",
]
