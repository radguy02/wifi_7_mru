"""Tests for mrucora.seeding (PLAN task 0.3).

The full acceptance check (same config + seed gives the same topology) is completed by the
topology snapshot test in M2, which builds on these streams.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrucora.seeding import STREAMS, topology_rng


def test_same_inputs_same_stream() -> None:
    a = topology_rng(42, 7, "placement").random(100)
    b = topology_rng(42, 7, "placement").random(100)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("seed", "index", "stream"),
    [(43, 7, "placement"), (42, 8, "placement"), (42, 7, "shadowing")],
)
def test_any_change_gives_different_stream(seed: int, index: int, stream: str) -> None:
    base = topology_rng(42, 7, "placement").random(100)
    other = topology_rng(seed, index, stream).random(100)
    assert not np.array_equal(base, other)


def test_streams_do_not_shift_each_other() -> None:
    # Consuming one stream heavily must not change what another stream produces.
    ref = topology_rng(1, 0, "placement").random(10)
    topology_rng(1, 0, "traffic").random(10_000)
    np.testing.assert_array_equal(topology_rng(1, 0, "placement").random(10), ref)


def test_stream_ids_unique() -> None:
    assert len(set(STREAMS.values())) == len(STREAMS)


@pytest.mark.parametrize(
    ("seed", "index", "stream"), [(-1, 0, "placement"), (0, -1, "placement"), (0, 0, "nope")]
)
def test_bad_arguments(seed: int, index: int, stream: str) -> None:
    with pytest.raises(ValueError):
        topology_rng(seed, index, stream)
