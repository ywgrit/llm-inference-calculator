from dataclasses import FrozenInstanceError, replace

import pytest

from kvcalc.core.paging import PageAllocation, allocate_pages
from kvcalc.domain.model import ConfigError


def test_pages_each_request_before_summing():
    allocation = allocate_pages((17, 31, 32), block_size=16)

    assert allocation.lengths == (17, 31, 32)
    assert allocation.per_request_allocated_tokens == (32, 32, 32)
    assert allocation.effective_tokens == 80
    assert allocation.allocated_tokens == 96
    assert allocation.wasted_tokens == 16


def test_zero_length_allocates_no_page():
    allocation = allocate_pages((0,), 16)

    assert allocation.per_request_allocated_tokens == (0,)
    assert allocation.allocated_tokens == 0
    assert allocation.wasted_tokens == 0


@pytest.mark.parametrize("lengths", [17, "17", (True,), (-1,), (1.0,)])
def test_page_allocation_rejects_invalid_length_sequences(lengths):
    with pytest.raises(ConfigError, match="lengths"):
        allocate_pages(lengths, 16)


@pytest.mark.parametrize("block_size", [True, 0, -1, 1.0])
def test_page_allocation_rejects_invalid_block_sizes(block_size):
    with pytest.raises(ConfigError, match="block_size"):
        allocate_pages((1,), block_size)


def test_page_allocation_is_deeply_immutable_and_rejects_forged_totals():
    source = [1, 17]
    allocation = allocate_pages(source, 16)
    source[0] = 99

    assert allocation.lengths == (1, 17)
    assert allocation.per_request_allocated_tokens == (16, 32)
    with pytest.raises(FrozenInstanceError):
        allocation.lengths = (99, 17)
    with pytest.raises(ConfigError, match="allocated_tokens"):
        replace(allocation, allocated_tokens=47)


def test_page_allocation_direct_construction_validates_every_derived_field():
    with pytest.raises(ConfigError, match="per_request_allocated_tokens"):
        PageAllocation(
            lengths=(1,),
            block_size=16,
            effective_tokens=1,
            per_request_allocated_tokens=(1,),
            allocated_tokens=1,
            wasted_tokens=0,
        )


def test_page_allocation_direct_construction_normalizes_allocated_token_lists():
    allocation = PageAllocation(
        lengths=[1, 17],
        block_size=16,
        effective_tokens=18,
        per_request_allocated_tokens=[16, 32],
        allocated_tokens=48,
        wasted_tokens=30,
    )

    assert allocation.lengths == (1, 17)
    assert allocation.per_request_allocated_tokens == (16, 32)
