"""Velocity-derived acoustic reflectivity priors and reproducible previews."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def gardner_density(vp, coefficient=310.0, exponent=0.25):
    """Vp in m/s -> rho in kg/m^3, before any IBM ghost extrapolation."""
    vp = np.asarray(vp, dtype=np.float64)
    if not np.all(np.isfinite(vp)) or np.any(vp <= 0):
        raise ValueError("Gardner density requires finite, strictly positive Vp")
    if not np.isfinite(coefficient) or coefficient <= 0 or not np.isfinite(exponent):
        raise ValueError("Gardner coefficient must be positive and exponent finite")
    density = coefficient * np.power(vp, exponent)
    if not np.all(np.isfinite(density)) or np.any(density <= 0):
        raise ValueError("Gardner density is not finite and strictly positive")
    return density


def pack_reflectivity(rx, rz, update_mask, model_scale):
    if not np.isfinite(model_scale) or model_scale <= 0:
        raise ValueError("model_scale must be finite and positive")
    return np.concatenate((rx[update_mask], rz[update_mask])) / model_scale


def unpack_reflectivity(x, initial_rx, initial_rz, update_mask, model_scale):
    """Optimize absolute R; retain the initial prior in non-updated cells."""
    nparam = int(np.count_nonzero(update_mask))
    if np.shape(x) != (2 * nparam,):
        raise ValueError(f"expected optimization vector of length {2 * nparam}")
    rx, rz = initial_rx.copy(), initial_rz.copy()
    rx[update_mask] = model_scale * x[:nparam]
    rz[update_mask] = model_scale * x[nparam:]
    return rx, rz


def plot_initial_reflectivity(path: Path, rx, rz, x_m, z_m, surface_m, active):
    """Plot the actual initial fields, without percentile clipping or titles."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    maximum = max(float(np.max(np.abs(rx))), float(np.max(np.abs(rz))), 1e-12)
    decade = 10.0 ** np.floor(np.log10(maximum))
    limit = float(np.ceil(maximum / decade * 2) / 2 * decade)
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 14,
                         "axes.linewidth": 1.0, "savefig.facecolor": "white"}):
        extent = [x_m[0] / 1000, x_m[-1] / 1000, z_m[-1] / 1000, z_m[0] / 1000]
        # Explicit equal-sized map and colorbar rectangles avoid layout-engine
        # disagreement between equal-aspect images and appended colorbars.
        map_height_inches = 15 * .37 * (extent[2] - extent[3]) / (extent[1] - extent[0])
        figure_height = map_height_inches + 1.05
        bottom, height = .70 / figure_height, map_height_inches / figure_height
        fig = plt.figure(figsize=(15, figure_height))
        axes = [fig.add_axes([left, bottom, .37, height]) for left in (.05, .54)]
        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad("#eaeaea")
        for index, (ax, field, component) in enumerate(zip(axes, (rx, rz), ("x", "z"))):
            artist = ax.imshow(np.ma.masked_where(~active, field), cmap=cmap,
                               vmin=-limit, vmax=limit, origin="upper", extent=extent,
                               interpolation="nearest", aspect="equal")
            ax.plot(x_m / 1000, surface_m / 1000, "k", linewidth=1.0)
            ax.text(0.02, 0.95, rf"({chr(97 + index)})  $R_{component}$", transform=ax.transAxes,
                    va="top", bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})
            ax.set_xlabel(r"Horizontal distance $x$ (km)")
            if extent[1] >= 5:
                ax.set_xticks(np.arange(0, extent[1] + 1e-6, 5.0))
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((0, 0))
            cax = fig.add_axes([(.05, .54)[index] + .385, bottom, .012, height])
            cb = fig.colorbar(artist, cax=cax, ticks=np.linspace(-limit, limit, 7), format=formatter)
            cb.set_label(rf"$R_{component}$ (m$^{{-1}}$)")
            if index:
                ax.tick_params(labelleft=False)
        axes[0].set_ylabel(r"Depth $z$ (km)")
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".svg"), dpi=300)
        plt.close(fig)
    return limit
