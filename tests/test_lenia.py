import numpy as np
import pytest

from noogenesis import Lenia
from noogenesis.substrates._grid import distance_grid


def test_kernel_is_normalised_ring():
    lenia = Lenia(R=10)
    kernel = lenia.kernel((64, 64))
    assert kernel.sum() == pytest.approx(1.0)
    assert kernel.min() >= 0.0
    assert kernel[0, 0] == 0.0
    assert np.all(kernel[distance_grid((64, 64)) >= 10] == 0.0)
    # The single ring peaks halfway out.
    assert np.argmax(kernel[0, :32]) == 5


def test_multi_ring_kernel_has_one_bump_per_peak():
    kernel = Lenia(R=12, peaks=(1.0, 0.5)).kernel((64, 64))[0, :12]
    assert np.argmax(kernel[:6]) == 3
    assert np.argmax(kernel[6:]) + 6 == 9
    assert kernel[3] == pytest.approx(2 * kernel[9])


def test_growth_function():
    lenia = Lenia()
    assert lenia.growth(np.array(lenia.mu)) == pytest.approx(1.0)
    assert lenia.growth(np.array(1.0)) == pytest.approx(-1.0)


def test_uniform_state_grows_at_full_rate_when_potential_equals_mu():
    lenia = Lenia(R=8)
    state = np.full((48, 48), lenia.mu)
    np.testing.assert_allclose(lenia.potential(state), lenia.mu)
    np.testing.assert_allclose(lenia.step(state), lenia.mu + 1 / lenia.T)


def test_step_stays_in_unit_interval_and_empty_world_stays_empty():
    lenia = Lenia(R=8)
    state = lenia.random_state((48, 48), seed=0)
    out = lenia.run(state, 20)
    assert out.min() >= 0.0
    assert out.max() <= 1.0
    np.testing.assert_array_equal(lenia.step(np.zeros((48, 48))), 0.0)


def test_grid_must_exceed_kernel_diameter():
    with pytest.raises(ValueError):
        Lenia(R=13).kernel((24, 24))


@pytest.mark.parametrize("kwargs", [{"R": 0}, {"T": -1}, {"sigma": 0}, {"peaks": ()}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Lenia(**kwargs)
