import numpy as np
import pytest

from noogenesis import Flip, Pulse, disk_mask, random_sites


@pytest.mark.parametrize(("radius", "cells"), [(0, 1), (1, 5), (2, 13), (3, 29)])
def test_disk_mask_counts_lattice_points(radius, cells):
    assert disk_mask((20, 20), (10, 10), radius).sum() == cells


def test_disk_mask_wraps_around_edges():
    mask = disk_mask((10, 10), (0, 0), 1)
    assert mask[0, 0] and mask[9, 0] and mask[0, 9] and mask[1, 0] and mask[0, 1]
    assert mask.sum() == 5


def test_pulse_adds_to_every_channel_without_touching_input():
    state = np.zeros((10, 10, 2))
    out = Pulse(center=(5, 5), radius=1, amplitude=0.25)(state)
    assert state.sum() == 0.0
    np.testing.assert_allclose(out.sum(axis=(0, 1)), [5 * 0.25, 5 * 0.25])
    assert out[5, 5, 0] == 0.25 and out[0, 0, 0] == 0.0


def test_flip_is_an_involution():
    rng = np.random.default_rng(0)
    state = (rng.random((10, 10)) < 0.5).astype(np.uint8)
    flip = Flip(center=(3, 3), radius=2)
    flipped = flip(state)
    assert (flipped != state).sum() == 13
    np.testing.assert_array_equal(flip(flipped), state)


def test_random_sites_are_distinct_and_inside_matter():
    state = np.zeros((20, 20, 1))
    state[5:10, 5:10] = 1.0
    sites = random_sites(state, 10, seed=0, min_value=0.5)
    assert len(set(sites)) == 10
    assert all(5 <= i < 10 and 5 <= j < 10 for i, j in sites)
    assert sites == random_sites(state, 10, seed=0, min_value=0.5)
    with pytest.raises(ValueError):
        random_sites(state, 26, min_value=0.5)
