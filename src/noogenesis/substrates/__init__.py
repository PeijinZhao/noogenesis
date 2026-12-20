"""Dynamical systems ("substrates") on a two-dimensional toroidal grid."""

from noogenesis.substrates.base import StepFn, Substrate, simulate
from noogenesis.substrates.controls import Diffusion, Frozen, Shift
from noogenesis.substrates.flow_lenia import FlowLenia, FlowLeniaRule, KernelSpec, reintegrate
from noogenesis.substrates.lenia import Lenia
from noogenesis.substrates.life import LifeLike

__all__ = [
    "Diffusion",
    "FlowLenia",
    "FlowLeniaRule",
    "Frozen",
    "KernelSpec",
    "Lenia",
    "LifeLike",
    "Shift",
    "StepFn",
    "Substrate",
    "reintegrate",
    "simulate",
]
