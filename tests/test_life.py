import numpy as np
import pytest

from noogenesis import LifeLike, simulate

GLIDER = [(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)]


def board(cells, shape=(12, 12), offset=(0, 0)):
    state = np.zeros(shape, dtype=np.uint8)
    for i, j in cells:
        state[(i + offset[0]) % shape[0], (j + offset[1]) % shape[1]] = 1
    return state


def test_glider_moves_one_cell_diagonally_every_four_steps():
    life = LifeLike()
    start = board(GLIDER, offset=(3, 3))
    np.testing.assert_array_equal(life.run(start, 4), board(GLIDER, offset=(4, 4)))


def test_glider_wraps_around_the_torus():
    life = LifeLike()
    start = board(GLIDER, shape=(8, 8))
    # 32 steps move the glider 8 cells, once around the 8 x 8 torus.
    np.testing.assert_array_equal(life.run(start, 32), start)


def test_blinker_has_period_two_and_block_is_still():
    life = LifeLike()
    blinker = board([(5, 4), (5, 5), (5, 6)])
    assert not np.array_equal(life.step(blinker), blinker)
    np.testing.assert_array_equal(life.run(blinker, 2), blinker)
    block = board([(2, 2), (2, 3), (3, 2), (3, 3)])
    np.testing.assert_array_equal(life.step(block), block)


def test_step_does_not_modify_its_input():
    life = LifeLike()
    start = LifeLike.random_state((16, 16), seed=1)
    copy = start.copy()
    life.step(start)
    np.testing.assert_array_equal(start, copy)


def test_rule_parsing_round_trip():
    highlife = LifeLike.from_rule("B36/S23")
    assert highlife.birth == {3, 6}
    assert highlife.survive == {2, 3}
    assert highlife.rule == "B36/S23"
    assert LifeLike().rule == "B3/S23"
    assert LifeLike.from_rule("b3/s").survive == frozenset()


@pytest.mark.parametrize("rule", ["B9/S23", "3/23", "B3S23", ""])
def test_invalid_rules_are_rejected(rule):
    with pytest.raises(ValueError):
        LifeLike.from_rule(rule)


def test_random_state_density_and_trajectory_shape():
    state = LifeLike.random_state((100, 100), density=0.3, seed=0)
    assert state.dtype == np.uint8
    assert abs(state.mean() - 0.3) < 0.02
    frames = simulate(LifeLike().step, state, steps=6, every=2)
    assert frames.shape == (3, 100, 100)
