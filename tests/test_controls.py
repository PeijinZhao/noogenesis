import numpy as np
import pytest

from noogenesis import Diffusion, Frozen, Pulse, Shift, pci_lz, perturbational_complexity


def test_frozen_returns_an_equal_copy():
    state = np.arange(12.0).reshape(3, 4)
    out = Frozen().step(state)
    np.testing.assert_array_equal(out, state)
    assert out is not state


def test_diffusion_conserves_mass_and_smooths():
    state = np.zeros((16, 16))
    state[8, 8] = 1.0
    out = Diffusion(rate=0.2).run(state, 10)
    assert out.sum() == pytest.approx(1.0)
    assert out.max() < 0.2
    assert out.min() >= 0.0


@pytest.mark.parametrize("rate", [0.0, -0.1, 0.3])
def test_diffusion_rejects_unstable_rates(rate):
    with pytest.raises(ValueError):
        Diffusion(rate=rate)


def test_shift_translates_rigidly():
    rng = np.random.default_rng(0)
    state = rng.random((10, 12, 2))
    np.testing.assert_array_equal(Shift((2, -3)).step(state), np.roll(state, (2, -3), (0, 1)))


def test_shift_response_is_the_stimulus_moving():
    state = np.zeros((32, 32, 1))
    result = perturbational_complexity(Shift((1, 0)).step, state, Pulse((5, 5), 2), steps=20)
    np.testing.assert_allclose(result.spread, 13 / 32**2)
    for t in (0, 9, 19):
        rows = np.flatnonzero(result.response[t].any(axis=1))
        assert rows.min() == 3 + t + 1 and rows.max() == 7 + t + 1


def test_shift_in_moving_frame_matches_frozen_even_across_boundaries():
    state = np.zeros((32, 32, 1))
    pulse = Pulse((30, 10), radius=3)
    shifted = perturbational_complexity(Shift().step, state, pulse, steps=20)
    frozen = perturbational_complexity(Frozen().step, state, pulse, steps=20)
    aligned = np.stack(
        [np.roll(frame, -t, axis=0) for t, frame in enumerate(shifted.response, start=1)]
    )
    np.testing.assert_array_equal(aligned, frozen.response)
    assert pci_lz(aligned.reshape(len(aligned), -1).T) == frozen.pci
    assert shifted.pci > frozen.pci
