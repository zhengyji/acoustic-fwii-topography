#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import correlate1d

from fwii2024.fd import D1_COEFFS
from fwii2024.topography import (
    apply_coefficient_extension,
    build_parametric_immersed_topography,
)
from fwii2024.types import Grid


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "canadian_foothills_15m"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_model(path: Path, nz: int, nx: int) -> np.ndarray:
    expected_bytes = nz * nx * 4
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"{path} must contain exactly {expected_bytes} bytes")
    values = np.fromfile(path, dtype="<f4")
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Check byte order and velocity units. Expected positive finite values in m/s.")
    return values.reshape((nz, nx), order="F").astype(np.float64)


def resample_regular(
    field: np.ndarray,
    dx: float,
    dz: float,
    target_dx: float,
    target_dz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nz, nx = field.shape
    old_x = np.arange(nx, dtype=np.float64) * dx
    old_z = np.arange(nz, dtype=np.float64) * dz
    new_x = np.arange(0.0, old_x[-1] + 1.0e-9, target_dx)
    new_z = np.arange(0.0, old_z[-1] + 1.0e-9, target_dz)

    along_x = np.empty((nz, new_x.size), dtype=np.float64)
    for iz in range(nz):
        along_x[iz] = np.interp(new_x, old_x, field[iz])
    output = np.empty((new_z.size, new_x.size), dtype=np.float64)
    for ix in range(new_x.size):
        output[:, ix] = np.interp(new_z, old_z, along_x[:, ix])
    return output, new_x, new_z


def extract_surface(
    vp: np.ndarray,
    z: np.ndarray,
    air_center: float,
    air_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    air_marker = np.abs(vp - air_center) <= air_tolerance
    first_solid = np.empty(vp.shape[1], dtype=np.int64)
    for ix in range(vp.shape[1]):
        column = air_marker[:, ix]
        non_air = np.flatnonzero(~column)
        if non_air.size == 0:
            raise ValueError(f"column {ix} contains no subsurface sample")
        first_solid[ix] = int(non_air[0])

    # The continuous interface lies halfway between the last air sample and
    # the first subsurface Cartesian sample.
    surface_depth = (first_solid.astype(np.float64) - 0.5) * (z[1] - z[0])
    surface_depth = np.maximum(surface_depth, 0.0)
    active = np.arange(vp.shape[0])[:, None] >= first_solid[None, :]
    return surface_depth, active, first_solid


def fill_above_surface(
    field: np.ndarray,
    first_solid: np.ndarray,
) -> np.ndarray:
    filled = np.asarray(field, dtype=np.float64).copy()
    for ix, iz in enumerate(first_solid):
        filled[:iz, ix] = filled[iz, ix]
    return filled


def build_ibm_reflectivity(
    vp: np.ndarray,
    rho: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    surface_depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    grid = Grid(
        nx=x.size,
        nz=z.size,
        nt=2,
        dx=float(x[1] - x[0]),
        dz=float(z[1] - z[0]),
        dt=1.0e-3,
        order=4,
    )
    def surface(values):
        return np.interp(np.clip(values, x[0], x[-1]), x, surface_depth)

    geometry = build_parametric_immersed_topography(
        grid,
        x,
        surface,
        None,
        None,
        ghost_band_cells=2,
        support_radius_initial_cells=2.5,
        support_radius_max_cells=8.0,
        support_radius_grow=1.15,
        eta_cutoff_cells=0.5,
        surface_representation="piecewise_linear",
    )
    if not np.array_equal(geometry.active, z[:, None] > surface_depth[None, :]):
        raise RuntimeError("IBM active mask differs from the picked surface mask")

    vp_interior = np.where(geometry.active, vp, 0.0)
    rho_interior = np.where(geometry.active, rho, 0.0)
    vp_extended = apply_coefficient_extension(geometry, vp_interior)
    rho_extended = apply_coefficient_extension(geometry, rho_interior)

    impedance = vp_extended * rho_extended
    reference = float(np.median(impedance[geometry.active]))
    normalized = impedance / reference
    derivative_x = correlate1d(
        normalized,
        D1_COEFFS[4],
        axis=1,
        mode="nearest",
    ) / grid.dx
    derivative_z = correlate1d(
        normalized,
        D1_COEFFS[4],
        axis=0,
        mode="nearest",
    ) / grid.dz
    rx = 0.5 * np.divide(
        derivative_x,
        normalized,
        out=np.zeros_like(derivative_x),
        where=normalized > 0.0,
    )
    rz = 0.5 * np.divide(
        derivative_z,
        normalized,
        out=np.zeros_like(derivative_z),
        where=normalized > 0.0,
    )
    rx[~geometry.active] = 0.0
    rz[~geometry.active] = 0.0
    stats = {
        "active_points": int(np.count_nonzero(geometry.active)),
        "ghost_points": int(np.count_nonzero(geometry.ghost)),
        "coefficient_extension_nnz": int(geometry.coefficient_extension.nnz),
    }
    return rx, rz, geometry.active, stats


def finite_stats(array: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    values = np.asarray(array[mask], dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "rms": float(np.sqrt(np.mean(values * values))),
    }


def plot_four_fields(
    path: Path,
    vp: np.ndarray,
    rho: np.ndarray,
    rx: np.ndarray,
    rz: np.ndarray,
    active: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    surface_depth: np.ndarray,
) -> None:
    extent = [x[0] / 1000.0, x[-1] / 1000.0, z[-1] / 1000.0, z[0] / 1000.0]
    cmap_model = plt.get_cmap("turbo").copy()
    cmap_model.set_bad("white")
    cmap_reflectivity = plt.get_cmap("seismic").copy()
    cmap_reflectivity.set_bad("white")
    shown_vp = np.where(active, vp, np.nan)
    shown_rho = np.where(active, rho, np.nan)
    shown_rx = np.where(active, rx, np.nan)
    shown_rz = np.where(active, rz, np.nan)
    r_limit = max(
        float(np.nanpercentile(np.abs(shown_rx), 99.5)),
        float(np.nanpercentile(np.abs(shown_rz), 99.5)),
    )

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.5), constrained_layout=True)
    panels = [
        (shown_vp, "(a) Vp", "m/s", cmap_model, None, None),
        (shown_rho, "(b) Density", "kg/m³", cmap_model, None, None),
        (shown_rx, "(c) Reflectivity Rx", "1/m", cmap_reflectivity, -r_limit, r_limit),
        (shown_rz, "(d) Reflectivity Rz", "1/m", cmap_reflectivity, -r_limit, r_limit),
    ]
    for ax, (field, title, label, cmap, vmin, vmax) in zip(axes.ravel(), panels):
        image = ax.imshow(
            field,
            origin="upper",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.plot(x / 1000.0, surface_depth / 1000.0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("x (km)")
        ax.set_ylabel("z (km)")
        fig.colorbar(image, ax=ax, pad=0.01, label=label)
    fig.suptitle(
        "Canadian Foothills model — 15 m × 15 m, IBM4 equation-consistent reflectivity",
        fontsize=15,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_single(
    path: Path,
    field: np.ndarray,
    active: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    surface_depth: np.ndarray,
    title: str,
    label: str,
    cmap: str,
    symmetric: bool = False,
) -> None:
    shown = np.where(active, field, np.nan)
    color_map = plt.get_cmap(cmap).copy()
    color_map.set_bad("white")
    limit = float(np.nanpercentile(np.abs(shown), 99.5)) if symmetric else None
    fig, ax = plt.subplots(figsize=(13.5, 5.4), constrained_layout=True)
    image = ax.imshow(
        shown,
        origin="upper",
        extent=[x[0] / 1000.0, x[-1] / 1000.0, z[-1] / 1000.0, z[0] / 1000.0],
        aspect="auto",
        interpolation="nearest",
        cmap=color_map,
        vmin=-limit if symmetric else None,
        vmax=limit if symmetric else None,
    )
    ax.plot(x / 1000.0, surface_depth / 1000.0, color="black", linewidth=0.9)
    ax.set_title(title)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("z (km)")
    fig.colorbar(image, ax=ax, pad=0.012, label=label)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the Canadian Foothills model on a 15 m square grid."
    )
    parser.add_argument(
        "--source", type=Path, required=True,
        help="Path to headerless little-endian float32 P-wave velocities (m/s), depth varying fastest.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-nx", type=int, default=1668)
    parser.add_argument("--source-nz", type=int, default=1000)
    parser.add_argument("--source-dx", type=float, default=15.0)
    parser.add_argument("--source-dz", type=float, default=10.0)
    parser.add_argument("--target-dx", type=float, default=15.0)
    parser.add_argument("--target-dz", type=float, default=15.0)
    parser.add_argument("--air-center", type=float, default=4000.0)
    parser.add_argument("--air-tolerance", type=float, default=0.5)
    parser.add_argument("--gardner-coefficient", type=float, default=310.0)
    parser.add_argument("--gardner-exponent", type=float, default=0.25)
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error("Provide the original velocity file with --source (see MODEL.md).")
    source_vp = read_model(args.source, args.source_nz, args.source_nx)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_z = np.arange(args.source_nz, dtype=np.float64) * args.source_dz
    source_surface, _, source_first_solid = extract_surface(
        source_vp,
        source_z,
        args.air_center,
        args.air_tolerance,
    )
    # Remove the 4000 m/s air marker before regular-grid interpolation so a
    # 15 m target node between two 10 m source nodes cannot acquire an
    # artificial air/subsurface velocity mixture.
    source_vp_filled = fill_above_surface(source_vp, source_first_solid)
    sampled_vp, x, z = resample_regular(
        source_vp_filled,
        args.source_dx,
        args.source_dz,
        args.target_dx,
        args.target_dz,
    )
    raw_sampled_vp, raw_x, raw_z = resample_regular(
        source_vp,
        args.source_dx,
        args.source_dz,
        args.target_dx,
        args.target_dz,
    )
    if not np.array_equal(raw_x, x) or not np.array_equal(raw_z, z):
        raise RuntimeError("raw and filled target coordinates differ")
    source_x = np.arange(args.source_nx, dtype=np.float64) * args.source_dx
    continuous_surface = np.interp(x, source_x, source_surface)
    # Retain the half-grid IBM convention on the new 15 m Cartesian mesh.
    # Exact ties are placed on the deeper of the two half-grid candidates.
    first_solid = np.floor(
        continuous_surface / args.target_dz + 1.0
    ).astype(np.int64)
    first_solid = np.clip(first_solid, 1, z.size - 1)
    surface_depth = (
        first_solid.astype(np.float64) - 0.5
    ) * args.target_dz
    active = z[:, None] > surface_depth[None, :] + 1.0e-10
    vp = fill_above_surface(sampled_vp, first_solid)
    rho = args.gardner_coefficient * np.power(vp, args.gardner_exponent)
    rx, rz, ibm_active, ibm_stats = build_ibm_reflectivity(
        vp,
        rho,
        x,
        z,
        surface_depth,
    )
    if not np.array_equal(active, ibm_active):
        raise RuntimeError("picked and IBM active masks differ")

    npz_path = args.output_dir / "canadian_foothills_15m_fields.npz"
    np.savez_compressed(
        npz_path,
        x_m=x,
        z_m=z,
        vp_true_mps=vp.astype(np.float32),
        rho_kgm3=rho.astype(np.float32),
        surface_depth_m=surface_depth.astype(np.float64),
        active_mask=active,
        first_subsurface_iz=first_solid,
        true_rx_1pm=rx.astype(np.float64),
        true_rz_1pm=rz.astype(np.float64),
        raw_vp_with_air_marker_mps=raw_sampled_vp.astype(np.float32),
    )

    figure_path = args.output_dir / "canadian_foothills_15m_vp_rho_rx_rz.png"
    plot_four_fields(
        figure_path,
        vp,
        rho,
        rx,
        rz,
        active,
        x,
        z,
        surface_depth,
    )
    plot_single(
        args.output_dir / "canadian_foothills_15m_vp.png",
        vp,
        active,
        x,
        z,
        surface_depth,
        "Canadian Foothills Vp — 15 m × 15 m",
        "Vp (m/s)",
        "turbo",
    )
    plot_single(
        args.output_dir / "canadian_foothills_15m_rho.png",
        rho,
        active,
        x,
        z,
        surface_depth,
        "Canadian Foothills density — Gardner relation, 15 m × 15 m",
        "density (kg/m³)",
        "turbo",
    )
    plot_single(
        args.output_dir / "canadian_foothills_15m_rx.png",
        rx,
        active,
        x,
        z,
        surface_depth,
        "Canadian Foothills equation-consistent Rx — IBM4",
        "Rx (1/m)",
        "seismic",
        symmetric=True,
    )
    plot_single(
        args.output_dir / "canadian_foothills_15m_rz.png",
        rz,
        active,
        x,
        z,
        surface_depth,
        "Canadian Foothills equation-consistent Rz — IBM4",
        "Rz (1/m)",
        "seismic",
        symmetric=True,
    )

    metadata = {
        "description": "Canadian Foothills model resampled to a 15 m square grid",
        "source": {
            "path": args.source.name,
            "sha256": sha256(args.source),
            "shape_nz_nx": [args.source_nz, args.source_nx],
            "spacing_dz_dx_m": [args.source_dz, args.source_dx],
            "dtype": "float32",
            "layout": "column-major field[z,x]",
            "air_marker_mps": args.air_center,
            "air_marker_tolerance_mps": args.air_tolerance,
        },
        "target": {
            "shape_nz_nx": [int(z.size), int(x.size)],
            "spacing_dz_dx_m": [args.target_dz, args.target_dx],
            "x_range_m": [float(x[0]), float(x[-1])],
            "z_range_m": [float(z[0]), float(z[-1])],
            "surface_depth_min_max_m": [
                float(np.min(surface_depth)),
                float(np.max(surface_depth)),
            ],
            "sampling": (
                "bilinear regular-grid interpolation after replacing the air "
                "marker by the first subsurface value; the source half-grid "
                "surface is snapped to the nearest 15 m half-grid interface"
            ),
            "source_surface_to_target_max_abs_shift_m": float(
                np.max(np.abs(surface_depth - continuous_surface))
            ),
        },
        "density": {
            "formula": "rho = coefficient * Vp ** exponent, Vp in m/s and rho in kg/m^3",
            "coefficient": args.gardner_coefficient,
            "exponent": args.gardner_exponent,
        },
        "reflectivity": {
            "definition": "R = 0.5 * grad(rho*Vp)/(rho*Vp)",
            "space_order": 4,
            "surface_treatment": (
                "half-grid piecewise-linear surface, exact closest-segment "
                "projection, and Caunt Taylor/pseudoinverse IBM4 coefficient extension"
            ),
            **ibm_stats,
        },
        "statistics_active_domain": {
            "vp_mps": finite_stats(vp, active),
            "rho_kgm3": finite_stats(rho, active),
            "rx_1pm": finite_stats(rx, active),
            "rz_1pm": finite_stats(rz, active),
        },
        "files": {
            "npz": npz_path.name,
            "combined_figure": figure_path.name,
            "vp_figure": "canadian_foothills_15m_vp.png",
            "rho_figure": "canadian_foothills_15m_rho.png",
            "rx_figure": "canadian_foothills_15m_rx.png",
            "rz_figure": "canadian_foothills_15m_rz.png",
        },
    }
    metadata_path = args.output_dir / "canadian_foothills_15m_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
