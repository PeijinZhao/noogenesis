"""Rendering helpers: states to images, trajectories to GIFs, responses to raster plots.

Requires matplotlib, which also provides Pillow for image output.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from noogenesis.measures import PCIResult


def to_rgb(state: np.ndarray, vmax: float | None = None, cmap: str = "inferno") -> np.ndarray:
    """Convert a state to an 8-bit RGB image of shape ``(H, W, 3)``.

    Two-dimensional and single-channel states are coloured with ``cmap``. States with two
    or three channels are mapped directly to red, green and blue. Values are scaled by
    ``vmax``, which defaults to the state's maximum. Pass a fixed ``vmax`` when rendering
    a sequence so that frames share one colour scale.
    """
    a = np.asarray(state, dtype=float)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[..., 0]
    scale = vmax if vmax is not None else max(float(a.max()), 1e-12)
    a = np.clip(a / scale, 0.0, 1.0)
    if a.ndim == 2:
        rgba = matplotlib.colormaps[cmap](a)
        return (rgba[..., :3] * 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] in (2, 3):
        rgb = np.zeros((*a.shape[:2], 3))
        rgb[..., : a.shape[2]] = a
        return (rgb * 255).astype(np.uint8)
    raise ValueError(f"cannot render a state of shape {a.shape}")


def _image(rgb: np.ndarray, scale: int) -> Image.Image:
    image = Image.fromarray(rgb)
    if scale != 1:
        image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
    return image


def save_image(rgb: np.ndarray, path: str | Path, scale: int = 1) -> None:
    """Save one RGB frame, enlarged ``scale`` times without smoothing."""
    _image(rgb, scale).save(path)


def save_gif(frames: Sequence[np.ndarray], path: str | Path, fps: int = 20, scale: int = 1) -> None:
    """Save RGB frames as a looping GIF."""
    if not frames:
        raise ValueError("no frames to save")
    images = [_image(frame, scale) for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=max(1, round(1000 / fps)),
        loop=0,
        optimize=True,
    )


def plot_response(result: PCIResult, ax: Axes | None = None, title: str | None = None) -> Axes:
    """Draw the binarised response as a raster: cells sorted by activity against time.

    Cells that never respond are left out, so the plot shows the part of the matrix that
    carries information.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    sources = result.sources
    active = sources[sources.any(axis=1)]
    if active.size:
        ax.imshow(
            active,
            aspect="auto",
            interpolation="nearest",
            cmap="Greys",
            origin="lower",
            vmin=0,
            vmax=1,
        )
    ax.set_xlabel("time step after stimulus")
    ax.set_ylabel("responding cells (sorted)")
    label = f"PCI = {result.pci:.3f}"
    ax.set_title(f"{title}\n{label}" if title else label, fontsize=9)
    return ax
