#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
from pathlib import Path

# Keep Python-side BLAS/SciPy work single-threaded. The native backend sets
# its own OpenMP thread count for each MPI rank.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import matplotlib

# Batch compute nodes normally have no display server.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import correlate1d, gaussian_filter
from scipy.optimize import minimize

from fwii2024.fd import D1_COEFFS
from fwii2024.free_surface import (
    build_four_sided_cpml_model,
    build_three_sided_cpml_model,
    build_three_sided_sponge_model,
)
from fwii2024.model import ricker
from fwii2024.topography import (
    ImmersedTopography,
    apply_coefficient_extension,
    build_gaussian_immersed_topography,
    build_multigaussian_immersed_topography,
    build_parametric_immersed_topography,
    ibm4_polynomial_extension_test,
    topography_checkpoint_reconstruction_test,
    topography_full_gradient_test,
    topography_step_adjoint_test,
)
from fwii2024.types import Grid, Shot
from fwii2024.hybrid_stage4 import HybridBackendRunner, export_hybrid_case
from fwii2024.initial_reflectivity import (
    gardner_density, pack_reflectivity, unpack_reflectivity, plot_initial_reflectivity,
)


BASE_DIR = Path(__file__).resolve().parent


def load_canadian_foothills_physical_model(
    args: argparse.Namespace,
    grid: Grid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Load and strictly validate a packaged Canadian Foothills model."""
    path = Path(args.model_npz)
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"Canadian Foothills model file not found: {path}")
    with np.load(path) as data:
        required = {
            "x_m",
            "z_m",
            "vp_true_mps",
            "rho_kgm3",
            "surface_depth_m",
            "active_mask",
        }
        missing = sorted(required.difference(data.files))
        if missing:
            raise KeyError(f"Canadian Foothills NPZ is missing fields: {missing}")
        x_m = np.asarray(data["x_m"], dtype=np.float64)
        z_m = np.asarray(data["z_m"], dtype=np.float64)
        true_vp = np.asarray(data["vp_true_mps"], dtype=np.float64)
        density = np.asarray(data["rho_kgm3"], dtype=np.float64)
        surface_depth = np.asarray(data["surface_depth_m"], dtype=np.float64)
        packaged_active = np.asarray(data["active_mask"], dtype=bool)
        has_packaged_reflectivity = (
            "true_rx_1pm" in data.files and "true_rz_1pm" in data.files
        )

    expected_shape = (grid.nz, grid.nx)
    for name, field in (("vp_true_mps", true_vp), ("rho_kgm3", density)):
        if field.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {field.shape}, expected {expected_shape}"
            )
        if not np.all(np.isfinite(field)):
            raise ValueError(f"{name} contains non-finite values")
        if np.any(field <= 0.0):
            raise ValueError(f"{name} must be strictly positive")
    if x_m.shape != (grid.nx,) or z_m.shape != (grid.nz,):
        raise ValueError("x_m/z_m lengths do not match the Canadian model arrays")
    if surface_depth.shape != (grid.nx,):
        raise ValueError("surface_depth_m length must match physical_nx")
    if packaged_active.shape != expected_shape:
        raise ValueError("active_mask shape does not match the Canadian model arrays")
    if not np.all(np.isfinite(surface_depth)):
        raise ValueError("surface_depth_m contains non-finite values")
    if np.any(surface_depth <= z_m[0]) or np.any(surface_depth >= z_m[-1]):
        raise ValueError("the sampled surface must lie inside the physical z range")
    if not np.allclose(x_m, grid.x, rtol=0.0, atol=1.0e-6):
        raise ValueError("Canadian x coordinates do not match the configured grid")
    if not np.allclose(z_m, grid.z, rtol=0.0, atol=1.0e-6):
        raise ValueError("Canadian z coordinates do not match the configured grid")
    expected_active = grid.z[:, None] > surface_depth[None, :] + 1.0e-10
    if not np.array_equal(packaged_active, expected_active):
        raise ValueError(
            "packaged active_mask is inconsistent with surface_depth_m and z_m"
        )

    source_metadata: dict[str, object] = {
        "type": "packaged_canadian_foothills_npz",
        "path": str(path),
        "shape_nz_nx": [int(grid.nz), int(grid.nx)],
        "x_range_m": [float(x_m[0]), float(x_m[-1])],
        "z_range_m": [float(z_m[0]), float(z_m[-1])],
        "surface_depth_min_max_m": [
            float(np.min(surface_depth)),
            float(np.max(surface_depth)),
        ],
        "density": "rho = 310 * Vp**0.25, stored in the NPZ",
        "provided_reflectivity": (
            "present for provenance but deliberately recomputed after full-grid "
            "PML and Caunt-IBM coefficient extension"
            if has_packaged_reflectivity
            else "not present"
        ),
        "reflectivity_used": (
            "0.5*grad(rho*Vp)/(rho*Vp), using the same fourth-order centered "
            "derivative after full-grid Caunt-IBM coefficient extension"
        ),
    }
    return true_vp, density, surface_depth, source_metadata


def build_sampled_piecewise_linear_immersed_topography(
    args: argparse.Namespace,
    grid: Grid,
    x_coordinates: np.ndarray,
    physical_surface_depth: np.ndarray,
    left_pad: int,
    right_pad: int,
):
    """Half-grid surface polyline with exact closest-segment IBM projections."""
    extended_samples = np.pad(
        np.asarray(physical_surface_depth, dtype=np.float64),
        (left_pad, right_pad),
        mode="edge",
    )
    if extended_samples.shape != (grid.nx,):
        raise ValueError("extended surface length does not match computational nx")

    def surface(x):
        clipped = np.clip(x, x_coordinates[0], x_coordinates[-1])
        return np.interp(clipped, x_coordinates, extended_samples)

    geometry = build_parametric_immersed_topography(
        grid,
        x_coordinates,
        surface,
        None,
        None,
        ghost_band_cells=args.ibm_ghost_band_cells,
        support_radius_initial_cells=args.ibm_support_radius_initial_cells,
        support_radius_max_cells=args.ibm_support_radius_max_cells,
        support_radius_grow=args.ibm_support_radius_grow,
        eta_cutoff_cells=args.ibm_eta_cutoff_cells,
        surface_representation="piecewise_linear",
    )
    nodal_error = float(np.max(np.abs(geometry.surface_depth - extended_samples)))
    physical_first_active = np.argmax(
        grid.z[:, None]
        > np.asarray(physical_surface_depth, dtype=np.float64)[None, :]
        + 1.0e-10,
        axis=0,
    )
    expected_half_grid_surface = (
        physical_first_active.astype(np.float64) - 0.5
    ) * grid.dz
    half_grid_error = float(
        np.max(
            np.abs(
                np.asarray(physical_surface_depth, dtype=np.float64)
                - expected_half_grid_surface
            )
        )
    )
    segment_slopes = np.diff(extended_samples) / np.diff(x_coordinates)
    metadata = {
        "interpolation": (
            "piecewise-linear polyline through all half-grid interface samples"
        ),
        "projection": (
            "exact Euclidean closest point on all polyline segments; no spline "
            "or Newton projection is used"
        ),
        "interface_definition": (
            "if row k is the last air point and k+1 is the first active point, "
            "the interface is at vertical index k+0.5"
        ),
        "pml_extension": (
            "physical edge depth is repeated at every guard/PML node, producing "
            "horizontal polyline segments through the side absorbers"
        ),
        "surface_sample_max_abs_error_m": nodal_error,
        "half_grid_interface_max_abs_error_m": half_grid_error,
        "segment_count": int(len(extended_samples) - 1),
        "maximum_abs_segment_slope": float(np.max(np.abs(segment_slopes))),
    }
    if half_grid_error > 1.0e-9:
        raise RuntimeError("sampled surface is not located at half-grid interfaces")
    return geometry, metadata


def build_absorbing_top_geometry(
    grid: Grid,
    x_coordinates: np.ndarray,
    terrain_surface_depth: np.ndarray,
) -> ImmersedTopography:
    """Identity spatial operator for the no-free-surface control.

    The terrain curve is retained only for acquisition placement, inversion
    masking, plotting, and metadata. Propagation is active throughout the
    rectangular grid, with no pressure-release ghost constraints; upward waves
    leave through the top CPML.
    """
    shape = (grid.nz, grid.nx)
    count = grid.nz * grid.nx
    zero = sp.csr_matrix((count, count), dtype=np.float64)
    identity = sp.eye(count, format="csr", dtype=np.float64)
    surface = np.asarray(terrain_surface_depth, dtype=np.float64)
    if surface.shape != (grid.nx,):
        raise ValueError("terrain_surface_depth must have one value per x grid point")
    return ImmersedTopography(
        surface_depth=surface.copy(),
        active=np.ones(shape, dtype=bool),
        ghost=np.zeros(shape, dtype=bool),
        extension=identity,
        coefficient_extension=identity,
        dx_correction=zero,
        dz_correction=zero,
        dxx_correction=zero,
        dzz_correction=zero,
        x_coordinates=x_coordinates.copy(),
        z_coordinates=grid.z.copy(),
        ibm_order=4,
    )


def compute_impedance_reflectivity(
    args: argparse.Namespace,
    grid: Grid,
    vp: np.ndarray,
    density: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    impedance = density * vp
    positive_impedance = impedance[
        np.isfinite(impedance) & (impedance > 0.0)
    ]
    if positive_impedance.size == 0:
        raise ValueError("reference impedance must be positive")
    reference_impedance = float(np.median(positive_impedance))
    normalized_impedance = impedance / reference_impedance
    impedance_x = correlate1d(
        normalized_impedance,
        D1_COEFFS[grid.order],
        axis=1,
        mode="nearest",
    ) / grid.dx
    impedance_z = correlate1d(
        normalized_impedance,
        D1_COEFFS[grid.order],
        axis=0,
        mode="nearest",
    ) / grid.dz
    true_rx = 0.5 * np.divide(
        impedance_x,
        normalized_impedance,
        out=np.zeros_like(impedance_x),
        where=normalized_impedance > 0.0,
    )
    true_rz = 0.5 * np.divide(
        impedance_z,
        normalized_impedance,
        out=np.zeros_like(impedance_z),
        where=normalized_impedance > 0.0,
    )
    return normalized_impedance, true_rx, true_rz


def smooth_initial_vp(args: argparse.Namespace, true_vp: np.ndarray) -> np.ndarray:
    sigma = float(args.initial_vp_smoothing_sigma_grid)
    if sigma < 0.0:
        raise ValueError("initial_vp_smoothing_sigma_grid must be non-negative")
    if float(args.initial_vp_smoothing_truncate) <= 0.0:
        raise ValueError("initial_vp_smoothing_truncate must be positive")
    if sigma == 0.0:
        return true_vp.copy()
    return gaussian_filter(
        true_vp,
        sigma=(sigma, sigma),
        mode="nearest",
        truncate=float(args.initial_vp_smoothing_truncate),
    )


def build_topographic_absorbing_model(
    args: argparse.Namespace,
    grid: Grid,
    velocity: np.ndarray,
    npml: int,
    top_depth_m: float | None = None,
):
    alpha_max = (
        np.pi * float(args.fpeak)
        if args.cpml_alpha_max is None
        else float(args.cpml_alpha_max)
    )
    if alpha_max < 0.0:
        raise ValueError("cpml_alpha_max must be non-negative")
    if args.upper_boundary == "absorbing":
        return build_four_sided_cpml_model(
            grid,
            velocity,
            npml=npml,
            top_depth_m=float(
                args.absorbing_top_depth_m if top_depth_m is None else top_depth_m
            ),
            pml_reflection=args.pml_reflection,
            pml_power=args.pml_power,
            cpml_kappa_max=1.0,
            cpml_alpha_max=alpha_max,
        )
    surface_iz = max(npml - 1, 0)
    if args.absorbing_boundary == "cpml":
        return build_three_sided_cpml_model(
            grid,
            velocity,
            npml=npml,
            surface_iz=surface_iz,
            pml_reflection=args.pml_reflection,
            pml_power=args.pml_power,
            cpml_kappa_max=1.0,
            cpml_alpha_max=alpha_max,
        )
    return build_three_sided_sponge_model(
        grid,
        velocity,
        npml=npml,
        surface_iz=surface_iz,
        pml_reflection=args.pml_reflection,
        pml_power=args.pml_power,
    )
