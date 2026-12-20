import json

import numpy as np
import pytest

from noogenesis import FlowLenia, FlowLeniaRule, KernelSpec
from noogenesis.substrates import reintegrate
from noogenesis.substrates._grid import distance_grid, sobel


def small_rule(seed=0, channels=1, n_kernels=3):
    return FlowLeniaRule.sample(seed=seed, n_kernels=n_kernels, channels=channels, radius=(4, 6))


def uniform_flow(shape, v0, v1, channels=1):
    flow = np.zeros((*shape, 2, channels))
    flow[:, :, 0] = v0
    flow[:, :, 1] = v1
    return flow


def test_sobel_measures_eight_times_the_slope():
    ramp = np.tile(np.arange(16.0)[:, None], (1, 16))
    grad = sobel(ramp)
    assert grad.shape == (16, 16, 2)
    np.testing.assert_allclose(grad[2:-2, :, 0], 8.0)
    np.testing.assert_allclose(grad[:, :, 1], 0.0)


def test_zero_flow_with_unit_square_is_identity():
    rng = np.random.default_rng(0)
    mass = rng.random((16, 16, 2))
    out = reintegrate(mass, np.zeros((16, 16, 2, 2)), dt=1.0, s=0.5)
    np.testing.assert_allclose(out, mass)


@pytest.mark.parametrize(("v0", "v1"), [(1, 0), (0, -2), (3, 1)])
def test_integer_flow_translates_mass(v0, v1):
    rng = np.random.default_rng(1)
    mass = rng.random((16, 16, 1))
    out = reintegrate(mass, uniform_flow((16, 16), v0, v1), dt=1.0, s=0.5)
    np.testing.assert_allclose(out, np.roll(mass, (v0, v1), axis=(0, 1)))


@pytest.mark.parametrize("s", [0.3, 0.5, 0.65, 1.2])
def test_reintegration_conserves_mass_and_positivity(s):
    rng = np.random.default_rng(2)
    mass = rng.random((20, 24, 2))
    flow = rng.normal(scale=4.0, size=(20, 24, 2, 2))
    out = reintegrate(mass, flow, dt=0.5, dd=5, s=s)
    assert out.min() >= 0.0
    np.testing.assert_allclose(out.sum(axis=(0, 1)), mass.sum(axis=(0, 1)), rtol=1e-12)


def test_kernels_are_normalised_and_bounded():
    model = FlowLenia(small_rule())
    kernels = model.kernels((48, 48))
    assert kernels.shape == (48, 48, 3)
    np.testing.assert_allclose(kernels.sum(axis=(0, 1)), 1.0)
    assert kernels.min() >= 0.0
    dist = distance_grid((48, 48))
    for idx, spec in enumerate(model.rule.kernels):
        assert np.all(kernels[dist >= 2.0 * spec.r * model.rule.R, idx] == 0.0)


def test_grid_too_small_for_kernels_is_rejected():
    model = FlowLenia(FlowLeniaRule.sample(seed=0, radius=(20, 21)))
    with pytest.raises(ValueError, match="too small"):
        model.kernels((32, 32))


@pytest.mark.parametrize("channels", [1, 2])
def test_dynamics_conserve_mass(channels):
    model = FlowLenia(small_rule(seed=3, channels=channels, n_kernels=4))
    state = model.random_state((40, 40), patch=16, seed=0)
    out = model.run(state, 40)
    assert out.shape == state.shape
    assert out.min() >= 0.0
    np.testing.assert_allclose(out.sum(), state.sum(), rtol=1e-10)


def test_crowded_matter_spreads_out():
    # Above the critical mass the flow is minus the mass gradient, so a dense blob diffuses.
    model = FlowLenia(small_rule())
    state = np.zeros((40, 40, 1))
    state[18:22, 18:22] = 3.0
    rows = np.arange(40)[:, None]

    def spread(a):
        total = a[..., 0]
        mean = (total * rows).sum() / total.sum()
        return (total * (rows - mean) ** 2).sum() / total.sum()

    assert spread(model.step(state)) > spread(state)


def test_step_does_not_modify_input_and_checks_shape():
    model = FlowLenia(small_rule())
    state = model.random_state((40, 40), patch=16, seed=0)
    copy = state.copy()
    model.step(state)
    np.testing.assert_array_equal(state, copy)
    with pytest.raises(ValueError, match="shape"):
        model.step(np.zeros((40, 40)))


def test_sampling_is_reproducible_and_covers_channel_pairs():
    rule = FlowLeniaRule.sample(seed=7, n_kernels=9, channels=3)
    assert rule == FlowLeniaRule.sample(seed=7, n_kernels=9, channels=3)
    assert rule != FlowLeniaRule.sample(seed=8, n_kernels=9, channels=3)
    assert {(k.c0, k.c1) for k in rule.kernels} == {(a, b) for a in range(3) for b in range(3)}


def test_rule_serialisation_round_trip(tmp_path):
    rule = FlowLeniaRule.sample(seed=5, n_kernels=4, channels=2)
    assert FlowLeniaRule.from_dict(json.loads(json.dumps(rule.to_dict()))) == rule
    path = tmp_path / "rule.json"
    rule.save(path)
    assert FlowLeniaRule.load(path) == rule


def test_bundled_presets_load_and_run():
    names = FlowLeniaRule.presets()
    assert names
    for name in names:
        model = FlowLenia(FlowLeniaRule.preset(name))
        state = model.random_state((128, 128), seed=0)
        np.testing.assert_allclose(model.run(state, 3).sum(), state.sum(), rtol=1e-10)
    with pytest.raises(ValueError, match="unknown preset"):
        FlowLeniaRule.preset("does-not-exist")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"a": (0.5,), "b": (1.0, 1.0), "w": (0.1,)},
        {"a": (0.5,), "b": (1.0,), "w": (0.0,)},
        {"a": (0.5,), "b": (1.0,), "w": (0.1,), "c1": 1},
    ],
)
def test_invalid_kernels_are_rejected(kwargs):
    with pytest.raises(ValueError):
        spec = KernelSpec(r=0.5, mu=0.2, sigma=0.05, h=1.0, **kwargs)
        FlowLeniaRule(R=10, kernels=(spec,), channels=1)


@pytest.mark.parametrize("kwargs", [{"dt": 0}, {"s": 0}, {"s": 6, "dd": 5}, {"beta_A": 0}])
def test_invalid_hyperparameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        FlowLenia(small_rule(), **kwargs)
