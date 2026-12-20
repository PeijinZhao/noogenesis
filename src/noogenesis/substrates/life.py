"""Life-like cellular automata: Conway's Game of Life and its B/S relatives."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from noogenesis.substrates.base import Substrate

_RULE = re.compile(r"^B(?P<birth>[0-8]*)/S(?P<survive>[0-8]*)$", re.IGNORECASE)


@dataclass(frozen=True)
class LifeLike(Substrate):
    """Binary outer-totalistic automaton with a Moore neighbourhood on a torus.

    A dead cell becomes alive when its number of live neighbours is in ``birth``. A live
    cell stays alive when the count is in ``survive``. The default rule, ``B3/S23``, is
    Conway's Game of Life. States are ``uint8`` arrays of zeros and ones.
    """

    birth: frozenset[int] = frozenset({3})
    survive: frozenset[int] = frozenset({2, 3})

    @classmethod
    def from_rule(cls, rule: str) -> LifeLike:
        """Build an automaton from B/S notation, for example ``"B36/S23"`` (HighLife)."""
        match = _RULE.match(rule.strip())
        if match is None:
            raise ValueError(f"expected a rule such as 'B3/S23', got {rule!r}")
        return cls(
            birth=frozenset(int(d) for d in match["birth"]),
            survive=frozenset(int(d) for d in match["survive"]),
        )

    @property
    def rule(self) -> str:
        """The rule in B/S notation."""
        birth = "".join(str(d) for d in sorted(self.birth))
        survive = "".join(str(d) for d in sorted(self.survive))
        return f"B{birth}/S{survive}"

    def step(self, state: np.ndarray) -> np.ndarray:
        alive = np.asarray(state) != 0
        neighbours = np.zeros(alive.shape, dtype=np.uint8)
        for di in (-1, 0, 1):
            shifted = np.roll(alive, di, axis=0)
            for dj in (-1, 0, 1):
                if di or dj:
                    neighbours += np.roll(shifted, dj, axis=1)
        born = ~alive & np.isin(neighbours, sorted(self.birth))
        survives = alive & np.isin(neighbours, sorted(self.survive))
        return (born | survives).astype(np.uint8)

    @staticmethod
    def random_state(
        shape: tuple[int, int] = (128, 128), density: float = 0.3, seed: int | None = None
    ) -> np.ndarray:
        """Return a random soup in which each cell is alive with probability ``density``."""
        rng = np.random.default_rng(seed)
        return (rng.random(shape) < density).astype(np.uint8)
