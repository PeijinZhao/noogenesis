import numpy as np
import pytest

from noogenesis import (
    Diffusion,
    Flip,
    Frozen,
    LifeLike,
    Pulse,
    perturbational_complexity,
    response_matrix,
    simulate,
)


def soup(shape=(32, 32), seed=0):
    return np.random.default_rng(seed).random((*shape, 1))


def test_frozen_dynamics_give_a_static_low_complexity_response():
    result = perturbational_complexity(
        Frozen().step, soup(), Pulse(center=(16, 16), radius=2), steps=30
    )
    assert result.response.shape == (30, 32, 32)
    np.testing.assert_allclose(result.spread, 13 / 32**2)
    assert result.active_fraction == pytest.approx(13 / 32**2)
    assert result.pci < 0.1


def test_no_perturbation_means_no_response():
    result = perturbational_complexity(
        Diffusion().step, soup(), Pulse(center=(5, 5), amplitude=0.0), steps=10
    )
    assert result.active_fraction == 0.0
    assert result.pci == 0.0


def test_diffusion_response_spreads_then_fades_below_threshold():
    # The pulse's mass (2.5) diffuses with peak ~ 1 / t, so it drops below the threshold at
    # t ~ 50, long before it could level out across the torus (2.5 / 1024 < 0.02).
    result = perturbational_complexity(
        Diffusion().step, soup(), Pulse(center=(16, 16), radius=1), steps=80, threshold=0.02
    )
    spread = result.spread
    peak = int(np.argmax(spread))
    assert spread[0] < spread[peak]
    assert spread[-1] == 0.0
    assert result.pci < 0.2


def test_chaotic_life_soup_is_more_complex_than_controls():
    life = LifeLike()
    state = life.run(LifeLike.random_state((48, 48), density=0.35, seed=2), 30)
    chaotic = perturbational_complexity(life.step, state, Flip(center=(24, 24)), steps=60)
    frozen = perturbational_complexity(Frozen().step, state, Flip(center=(24, 24)), steps=60)
    assert chaotic.pci > frozen.pci
    assert chaotic.active_fraction > frozen.active_fraction


def test_precomputed_baseline_gives_identical_results():
    state = soup()
    pulse = Pulse(center=(8, 20), radius=2)
    step = Diffusion().step
    fresh = perturbational_complexity(step, state, pulse, steps=25)
    reused = perturbational_complexity(
        step, state, pulse, steps=25, baseline=simulate(step, state, 25)
    )
    assert fresh.pci == reused.pci
    assert fresh.lz == reused.lz
    np.testing.assert_array_equal(fresh.response, reused.response)


def test_roi_restricts_the_analysed_cells():
    result = perturbational_complexity(
        Frozen().step,
        soup(),
        Pulse(center=(16, 16), radius=2),
        steps=5,
        roi=(slice(8, 24), slice(8, 24)),
    )
    assert result.response.shape == (5, 16, 16)
    assert result.sources.shape == (256, 5)


def test_response_matrix_sums_channels_and_validates_shapes():
    base = np.zeros((2, 3, 3, 2))
    pert = base.copy()
    pert[0, 1, 1] = [0.4, 0.4]
    response = response_matrix(base, pert, threshold=0.5)
    assert response.shape == (2, 3, 3)
    assert response.sum() == 1 and response[0, 1, 1]
    with pytest.raises(ValueError):
        response_matrix(base, pert[:1], threshold=0.5)


def test_steps_must_be_positive():
    with pytest.raises(ValueError):
        perturbational_complexity(Frozen().step, soup(), Pulse(center=(0, 0)), steps=0)
