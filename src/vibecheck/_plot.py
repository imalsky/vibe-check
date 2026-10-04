"""Figure conventions shared by the checks: palette, square panels, legends, colorbars.

Nothing here imports matplotlib at module load, so the core stays numpy-only.
The checks get pyplot from ``_utils.want_figures`` and pass it in. Figures
carry axis labels and legends only; the report's section heading and summary
say which check drew them and what it found.
"""

from __future__ import annotations

import numpy as np

# Okabe-Ito colours (yellow dropped), in cycle order, for categories such as splits.
CYC = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9")
INK = "#2b2b2b"  # the reference in a two-way comparison (true values, training data)
RED = "#CC3311"  # the model in a two-way comparison (predictions)
MS = 3.5  # marker size for data points, in points
PANEL = 4.5  # side of one square panel, in inches


def pastel(color: str, keep: float = 0.6) -> tuple[float, ...]:
    """Blend a ``#rrggbb`` colour toward white; ``keep`` is the fraction of the colour kept."""
    rgb = [int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    return tuple(1.0 - keep + keep * v for v in rgb)


def panels(plt, ncols: int = 1):
    """A figure of ``ncols`` square panels in one row. Returns ``(fig, axes)``."""
    fig, axes = plt.subplots(1, ncols, figsize=(PANEL * ncols, PANEL), constrained_layout=True)
    for ax in np.atleast_1d(axes):
        ax.set_box_aspect(1)
    return fig, axes


def map_panel(plt):
    """One square panel for a 2-D map, with room for a colorbar at its right."""
    return plt.subplots(figsize=(PANEL, PANEL))


def colorbar(fig, image, ax, label: str):
    """Colorbar at the right of ``ax``, exactly the panel's height."""
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    cax = make_axes_locatable(ax).append_axes("right", size="6%", pad=0.1)
    return fig.colorbar(image, cax=cax, label=label)


def legend(ax, **kwargs):
    """Place the legend in the corner that covers the fewest plotted points.

    Each corner is scored by the points (line vertices, scatter offsets, and
    patch outlines) inside a box about the legend's size; ties keep the order
    upper right, upper left, lower right, lower left. The axes limits are not
    changed to make room.
    """
    handles, _ = ax.get_legend_handles_labels()
    if not handles:
        return None
    points = _axes_fraction_points(ax)
    height = 0.07 * len(handles) + 0.04
    boxes = {
        "upper right": (0.55, 1.0, 1.0 - height, 1.0),
        "upper left": (0.0, 0.45, 1.0 - height, 1.0),
        "lower right": (0.55, 1.0, 0.0, height),
        "lower left": (0.0, 0.45, 0.0, height),
    }
    scores = {
        loc: int(np.sum(
            (points[:, 0] >= x0) & (points[:, 0] <= x1)
            & (points[:, 1] >= y0) & (points[:, 1] <= y1)
        ))
        for loc, (x0, x1, y0, y1) in boxes.items()
    }
    loc = min(scores, key=lambda corner: scores[corner])  # ties go to the first corner
    return ax.legend(loc=loc, frameon=False, **kwargs)


def _axes_fraction_points(ax) -> np.ndarray:
    """Every plotted point of ``ax`` in axes-fraction coordinates, as an ``(n, 2)`` array."""
    data = [np.asarray(line.get_xydata(), dtype=float).reshape(-1, 2) for line in ax.lines]
    data += [np.asarray(c.get_offsets(), dtype=float).reshape(-1, 2) for c in ax.collections]
    for patch in ax.patches:
        get_xy = getattr(patch, "get_xy", None)
        if get_xy is not None:
            data.append(np.asarray(get_xy(), dtype=float).reshape(-1, 2))
    if not data:
        return np.zeros((0, 2))
    xy = np.concatenate(data)
    xy = xy[np.isfinite(xy).all(axis=1)]
    # get_xlim and get_ylim apply any pending autoscaling, so transData is current.
    ax.get_xlim()
    ax.get_ylim()
    to_axes = ax.transData + ax.transAxes.inverted()
    return to_axes.transform(xy) if xy.size else np.zeros((0, 2))
