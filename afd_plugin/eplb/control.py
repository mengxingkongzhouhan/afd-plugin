# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Host-only EPLB control plane carried by the Async CAM rendezvous Store.

The Attention and FFN roles already share a ``torch.distributed.Store`` for the
Async CAM startup handshake. A rebalance reuses that channel instead of the
data path, so no CAM operator, payload or captured graph changes:

``request``  Attention leader announces epoch ``e`` (one cheap ``check`` per
             engine step for the other Attention ranks).
``parked``   an Attention rank stopped dispatching for epoch ``e``.
``window``   that rank's logical-expert load window for epoch ``e``.
``plan``     the leader's new placement, published only after every Attention
             rank parked.
``applied``  an FFN rank moved its expert weights for epoch ``e`` and may be
             used with the new placement.

FFN ranks only read ``plan`` after every ``parked`` key exists, and Attention
only installs the new routing table after every ``applied`` key exists, so no
token is ever dispatched with one role on the old placement and the other on
the new one. Every wait is bounded; a member that dies fails the pair instead
of silently serving a mismatched placement.

This module is CPU-only and has no torch/vLLM dependency; unit tests drive it
with an in-memory Store.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

DEFAULT_TIMEOUT_SECONDS = 120.0
POLL_SECONDS = 0.02


class EplbStore(Protocol):
    """The subset of ``torch.distributed.Store`` the control plane uses."""

    def set(self, key: str, value: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def check(self, keys: list[str]) -> bool: ...


@dataclass(frozen=True)
class EplbControl:
    """Epoch-scoped EPLB publication and barrier keys."""

    store: EplbStore
    prefix: str = "eplb"
    timeout_s: float = DEFAULT_TIMEOUT_SECONDS
    # Attention ranks park on a deterministic step count, so waiting for their
    # acknowledgements is an assertion, not a long synchronization point.
    park_timeout_s: float | None = None
    poll_s: float = POLL_SECONDS

    def _key(self, name: str, epoch: int, rank: int | None = None) -> str:
        if rank is None:
            return f"{self.prefix}/{name}/{epoch}"
        return f"{self.prefix}/{name}/{epoch}/{rank}"

    def _publish(self, key: str, value: bytes = b"1") -> None:
        self.store.set(key, value)

    def _wait(self, keys: list[str], what: str, timeout_s: float | None = None) -> None:
        limit = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + limit
        while True:
            if self.store.check(keys):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"EPLB {what} timed out after {limit:.0f}s; "
                    "the peer role may have stopped"
                )
            time.sleep(self.poll_s)

    # -- Attention leader -------------------------------------------------
    def request(self, epoch: int) -> None:
        self._publish(self._key("request", 0), str(epoch).encode())

    def requested_epoch(self) -> int | None:
        """Return the announced epoch, or ``None`` when no round is pending."""
        key = self._key("request", 0)
        if not self.store.check([key]):
            return None
        return int(self.store.get(key).decode())

    # -- Attention ranks --------------------------------------------------
    def publish_parked(self, epoch: int, rank: int) -> None:
        self._publish(self._key("parked", epoch, rank))

    def publish_window(self, epoch: int, rank: int, payload: bytes) -> None:
        self._publish(self._key("window", epoch, rank), payload)

    def wait_plan(self, epoch: int) -> bytes:
        key = self._key("plan", epoch)
        self._wait([key], f"plan for epoch {epoch}")
        return self.store.get(key)

    # -- FFN ranks --------------------------------------------------------
    def wait_parked(self, epoch: int, attn_ranks: range) -> None:
        self._wait(
            [self._key("parked", epoch, rank) for rank in attn_ranks],
            f"Attention ranks to park for epoch {epoch}",
            timeout_s=self.park_timeout_s,
        )

    def publish_plan(self, epoch: int, payload: bytes) -> None:
        self._publish(self._key("plan", epoch), payload)

    def publish_applied(self, epoch: int, rank: int) -> None:
        self._publish(self._key("applied", epoch, rank))

    def wait_applied(self, epoch: int, ffn_ranks: range) -> None:
        self._wait(
            [self._key("applied", epoch, rank) for rank in ffn_ranks],
            f"FFN ranks to apply epoch {epoch}",
        )

    # -- diagnostics ------------------------------------------------------
    def read_window(self, epoch: int, rank: int) -> bytes:
        return self.store.get(self._key("window", epoch, rank))


__all__ = ["EplbControl", "EplbStore", "DEFAULT_TIMEOUT_SECONDS", "POLL_SECONDS"]
