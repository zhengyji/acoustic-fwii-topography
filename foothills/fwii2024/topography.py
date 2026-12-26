from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline
from scipy.ndimage import correlate1d

from .fd import D1_COEFFS, D2_COEFFS, d1, d2
from .free_surface import (
    ForwardCheckpoint,
    FreeSurfaceRecord,
    Memory,
    _zero_memory,
)
from .types import Grid, Model, Shot


@dataclass(frozen=True)
class ImmersedTopography:
    surface_depth: np.ndarray
    active: np.ndarray
    ghost: np.ndarray
    extension: sp.csr_matrix
    coefficient_extension: sp.csr_matrix
    dx_correction: sp.csr_matrix
    dz_correction: sp.csr_matrix
    dxx_correction: sp.csr_matrix
    dzz_correction: sp.csr_matrix
    x_coordinates: np.ndarray
    z_coordinates: np.ndarray
    ibm_order: int = 4


_TAYLOR4_NTERMS = 15
_PROJECTION_DEDUP_DIGITS = 12


def _taylor4_value_row(
    x: float,
    z: float,
    x0: float,
    z0: float,
) -> np.ndarray:
    dx = x - x0
    dz = z - z0
    return np.asarray(
        [
            1.0,
            dx,
            dz,
            dx**2 / 2.0,
            dz**2 / 2.0,
            dx * dz,
            dx**3 / 6.0,
            dx**2 * dz / 2.0,
            dx * dz**2 / 2.0,
            dz**3 / 6.0,
            dx**4 / 24.0,
            dx**3 * dz / 6.0,
            dx**2 * dz**2 / 4.0,
            dx * dz**3 / 6.0,
            dz**4 / 24.0,
        ],
        dtype=np.float64,
    )


def _taylor4_laplacian_row(
    x: float,
    z: float,
    x0: float,
    z0: float,
) -> np.ndarray:
    dx = x - x0
    dz = z - z0
    return np.asarray(
        [
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            dx,
            dz,
            dx,
            dz,
            dx**2 / 2.0,
            dx * dz,
            0.5 * (dx**2 + dz**2),
            dx * dz,
            dz**2 / 2.0,
        ],
        dtype=np.float64,
    )


def _taylor4_biharmonic_row() -> np.ndarray:
    return np.asarray(
        [0.0] * 10 + [1.0, 0.0, 2.0, 0.0, 1.0],
        dtype=np.float64,
    )


def _ghost_mask(active: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        raise ValueError("ghost radius must be positive")
    ghost = np.zeros_like(active, dtype=bool)
    offsets = [(0, offset) for offset in range(-radius, radius + 1) if offset]
    offsets += [(offset, 0) for offset in range(-radius, radius + 1) if offset]
    nz, nx = active.shape
    for dz_offset, dx_offset in offsets:
        src_z0 = max(0, -dz_offset)
        src_z1 = min(nz, nz - dz_offset)
        src_x0 = max(0, -dx_offset)
        src_x1 = min(nx, nx - dx_offset)
        dst_z0 = src_z0 + dz_offset
        dst_z1 = src_z1 + dz_offset
        dst_x0 = src_x0 + dx_offset
        dst_x1 = src_x1 + dx_offset
        needed = (
            active[src_z0:src_z1, src_x0:src_x1]
            & ~active[dst_z0:dst_z1, dst_x0:dst_x1]
        )
        ghost[dst_z0:dst_z1, dst_x0:dst_x1] |= needed
    ghost &= ~active
    return ghost


class _TaylorGhostBuilder:
    """Caunt et al. fourth-order Taylor/pseudoinverse IBM builder."""

    def __init__(
        self,
        grid: Grid,
        x_coordinates: np.ndarray,
        surface_depth: np.ndarray,
        active: np.ndarray,
        ghost: np.ndarray,
        *,
        support_radius_initial_cells: float,
        support_radius_max_cells: float,
        support_radius_grow: float,
        eta_cutoff_cells: float,
        surface_representation: str = "cubic_spline",
        pressure_closure: str = "taylor",
    ) -> None:
        self.grid = grid
        self.active = active
        self.ghost = ghost
        self.nz, self.nx = active.shape
        self.scale = min(grid.dx, grid.dz)
        self.x = np.asarray(x_coordinates, dtype=np.float64) / self.scale
        self.z = grid.z / self.scale
        self.surface = np.asarray(surface_depth, dtype=np.float64) / self.scale
        self.dx = grid.dx / self.scale
        self.dz = grid.dz / self.scale
        self.eta_cutoff = float(eta_cutoff_cells)
        self.radius_initial = float(support_radius_initial_cells)
        self.radius_max = float(support_radius_max_cells)
        self.radius_grow = float(support_radius_grow)
        if self.radius_initial <= 0.0:
            raise ValueError("IBM initial support radius must be positive")
        if self.radius_max < self.radius_initial:
            raise ValueError("IBM maximum support radius must be >= initial radius")
        if self.radius_grow <= 1.0:
            raise ValueError("IBM support-radius growth factor must be > 1")
        if self.eta_cutoff < 0.0:
            raise ValueError("IBM eta cutoff must be non-negative")
        if surface_representation not in {"cubic_spline", "piecewise_linear"}:
            raise ValueError(
                "surface_representation must be cubic_spline or piecewise_linear"
            )
        self.surface_representation = surface_representation
        if pressure_closure not in {"taylor", "dirichlet_mirror"}:
            raise ValueError("Unknown immersed pressure closure")
        if pressure_closure == "dirichlet_mirror" and surface_representation != "piecewise_linear":
            raise ValueError("The Dirichlet mirror closure requires a piecewise linear surface")
        self.pressure_closure = pressure_closure
        self._mirror_cache: dict[tuple[int, int], tuple[list[int], np.ndarray]] = {}
        self.surface_spline = (
            CubicSpline(
                self.x,
                self.surface,
                bc_type="natural",
                extrapolate=True,
            )
            if surface_representation == "cubic_spline"
            else None
        )
        self._segment_x0 = self.x[:-1]
        self._segment_z0 = self.surface[:-1]
        self._segment_dx = np.diff(self.x)
        self._segment_dz = np.diff(self.surface)
        self._segment_length_squared = (
            self._segment_dx * self._segment_dx
            + self._segment_dz * self._segment_dz
        )
        if np.any(self._segment_length_squared <= 0.0):
            raise ValueError("surface polyline contains a zero-length segment")
        self._projection_cache: dict[tuple[float, float], tuple[float, float]] = {}
        self.first_active = np.argmax(active, axis=0).astype(np.int64)
        if np.any(~np.any(active, axis=0)):
            raise ValueError("some columns contain no active point below topography")
        self._pressure_cache: dict[
            tuple[int, int], tuple[np.ndarray, list[str], list[int | None]]
        ] = {}
        self._coefficient_cache: dict[
            tuple[int, int], tuple[np.ndarray, list[str], list[int | None]]
        ] = {}

    def _project_to_surface(
        self,
        x_grid: float,
        z_grid: float,
        max_iterations: int = 20,
        tolerance: float = 1.0e-12,
    ) -> tuple[float, float]:
        if self.surface_representation == "piecewise_linear":
            key = (round(float(x_grid), 12), round(float(z_grid), 12))
            cached = self._projection_cache.get(key)
            if cached is not None:
                return cached
            relative_x = x_grid - self._segment_x0
            relative_z = z_grid - self._segment_z0
            fraction = np.clip(
                (
                    relative_x * self._segment_dx
                    + relative_z * self._segment_dz
                )
                / self._segment_length_squared,
                0.0,
                1.0,
            )
            projected_x = self._segment_x0 + fraction * self._segment_dx
            projected_z = self._segment_z0 + fraction * self._segment_dz
            distance_squared = (
                (projected_x - x_grid) ** 2
                + (projected_z - z_grid) ** 2
            )
            closest_segment = int(np.argmin(distance_squared))
            result = (
                float(projected_x[closest_segment]),
                float(projected_z[closest_segment]),
            )
            self._projection_cache[key] = result
            return result

        if self.surface_spline is None:
            raise RuntimeError("cubic surface representation was not initialized")
        x_surface = float(np.clip(x_grid, self.x[0], self.x[-1]))
        for _ in range(max_iterations):
            height = float(self.surface_spline(x_surface))
            first = float(self.surface_spline(x_surface, 1))
            second = float(self.surface_spline(x_surface, 2))
            value = (x_surface - x_grid) + (height - z_grid) * first
            derivative = 1.0 + first * first + (height - z_grid) * second
            if abs(derivative) < 1.0e-14:
                break
            step = value / derivative
            new_x = float(np.clip(x_surface - step, self.x[0], self.x[-1]))
            x_surface = new_x
            if abs(step) < tolerance:
                break
        return x_surface, float(self.surface_spline(x_surface))

    def _build_local_system(
        self,
        center_iz: int,
        center_ix: int,
        *,
        pressure_constraints: bool,
    ) -> tuple[np.ndarray, list[str], list[int | None]]:
        cache = self._pressure_cache if pressure_constraints else self._coefficient_cache
        key = (center_iz, center_ix)
        if key in cache:
            return cache[key]

        x0 = float(self.x[center_ix])
        z0 = float(self.z[center_iz])
        radius = self.radius_initial * min(self.dx, self.dz)
        radius_limit = self.radius_max * min(self.dx, self.dz)

        while True:
            rows: list[np.ndarray] = []
            kinds: list[str] = []
            grid_ids: list[int | None] = []
            seen_boundary: set[tuple[float, float]] = set()

            ix_min = max(0, int(np.searchsorted(self.x, x0 - radius, side="left")))
            ix_max = min(
                self.nx - 1,
                int(np.searchsorted(self.x, x0 + radius, side="right")) - 1,
            )
            iz_min = max(0, int(np.searchsorted(self.z, z0 - radius, side="left")))
            iz_max = min(
                self.nz - 1,
                int(np.searchsorted(self.z, z0 + radius, side="right")) - 1,
            )

            for iz in range(iz_min, iz_max + 1):
                for ix in range(ix_min, ix_max + 1):
                    x_grid = float(self.x[ix])
                    z_grid = float(self.z[iz])
                    if (x_grid - x0) ** 2 + (z_grid - z0) ** 2 > radius * radius:
                        continue

                    x_surface, z_surface = self._project_to_surface(x_grid, z_grid)
                    boundary_cell = (
                        abs(x_surface - x_grid) <= 0.5 * self.dx
                        and abs(z_surface - z_grid) <= 0.5 * self.dz
                    )
                    if pressure_constraints and boundary_cell:
                        boundary_key = (
                            round(x_surface, _PROJECTION_DEDUP_DIGITS),
                            round(z_surface, _PROJECTION_DEDUP_DIGITS),
                        )
                        if boundary_key not in seen_boundary:
                            seen_boundary.add(boundary_key)
                            rows.extend(
                                [
                                    _taylor4_value_row(x_surface, z_surface, x0, z0),
                                    _taylor4_laplacian_row(
                                        x_surface, z_surface, x0, z0
                                    ),
                                    _taylor4_biharmonic_row(),
                                ]
                            )
                            kinds.extend(["boundary", "boundary", "boundary"])
                            grid_ids.extend([None, None, None])
                        continue

                    if self.active[iz, ix]:
                        if pressure_constraints and (
                            abs(x_surface - x_grid) <= self.eta_cutoff * self.dx
                            and abs(z_surface - z_grid) <= self.eta_cutoff * self.dz
                        ):
                            continue
                        rows.append(_taylor4_value_row(x_grid, z_grid, x0, z0))
                        kinds.append("interior")
                        grid_ids.append(
                            int(np.ravel_multi_index((iz, ix), (self.nz, self.nx)))
                        )

            if len(rows) >= _TAYLOR4_NTERMS:
                local = np.vstack(rows)
                if np.linalg.matrix_rank(local, tol=1.0e-12) >= _TAYLOR4_NTERMS:
                    result = (
                        np.linalg.pinv(local, rcond=1.0e-12),
                        kinds,
                        grid_ids,
                    )
                    cache[key] = result
                    return result

            if radius * self.radius_grow > radius_limit:
                raise RuntimeError(
                    "Taylor IBM support failed at "
                    f"iz={center_iz}, ix={center_ix}, "
                    f"pressure_constraints={pressure_constraints}, rows={len(rows)}"
                )
            radius *= self.radius_grow

    def _dirichlet_mirror(self, iz: int, ix: int) -> tuple[list[int], np.ndarray]:
        """Linear extrapolation through zero pressure at the nearest point on the polyline."""
        xg, zg = self.x[ix], self.z[iz]
        xb, zb = self._project_to_surface(xg, zg)
        distance = float(np.hypot(xb - xg, zb - zg))
        if distance <= 1.e-12:
            return [], np.empty(0)

        # Interpolate the mirror value from solid nodes only. If the mirror
        # cell is cut, continue along the same ray and scale by the distance
        # ratio; this preserves linear fields and bounds the row 1-norm by 1.
        nx, nz = (xb - xg) / distance, (zb - zg) / distance
        step = max(self.dx, self.dz)
        for shift in range(9):
            reach = distance + shift * step
            x = (xb + reach * nx - self.x[0]) / self.dx
            z = (zb + reach * nz - self.z[0]) / self.dz
            if not (0 <= x <= self.nx - 1 and 0 <= z <= self.nz - 1):
                break
            left, top = int(np.floor(x)), int(np.floor(z))
            fx, fz = x - left, z - top
            cols = np.array([left, int(np.ceil(x)), left, int(np.ceil(x))])
            rows = np.array([top, top, int(np.ceil(z)), int(np.ceil(z))])
            weights = np.array([(1-fx)*(1-fz), fx*(1-fz), (1-fx)*fz, fx*fz])
            keep = weights > 0
            if self.active[rows[keep], cols[keep]].all():
                return (rows[keep] * self.nx + cols[keep]).tolist(), -(distance / reach) * weights[keep]

        # At a kink the projected ray may re-enter air, or at an outer column
        # it may leave the mesh. The surface is single-valued, so the vertical
        # ray at this column provides an interior anchor through its own cut.
        cut = self.surface[ix]
        reach = max(0., cut - zg)
        anchor = max(self.first_active[ix], int(np.ceil((cut + reach - self.z[0]) / self.dz)))
        if anchor >= self.nz:
            raise ValueError("The physical solid is too thin for the mirror closure")
        return [int(anchor * self.nx + ix)], np.array([-reach / (self.z[anchor] - cut)])

    def _ghost_as_interior_combination(
        self,
        ghost_iz: int,
        ghost_ix: int,
        *,
        pressure_constraints: bool,
        center_iz: int | None = None,
        center_ix: int | None = None,
    ) -> tuple[list[int], np.ndarray]:
        if pressure_constraints and self.pressure_closure == "dirichlet_mirror":
            key = (ghost_iz, ghost_ix)
            if key not in self._mirror_cache:
                self._mirror_cache[key] = self._dirichlet_mirror(*key)
            return self._mirror_cache[key]
        if center_iz is None:
            center_iz = int(np.clip(self.first_active[ghost_ix], 0, self.nz - 1))
        if center_ix is None:
            center_ix = int(ghost_ix)
        local_pinv, kinds, grid_ids = self._build_local_system(
            center_iz,
            center_ix,
            pressure_constraints=pressure_constraints,
        )
        weights = _taylor4_value_row(
            float(self.x[ghost_ix]),
            float(self.z[ghost_iz]),
            float(self.x[center_ix]),
            float(self.z[center_iz]),
        ) @ local_pinv
        columns: list[int] = []
        coefficients: list[float] = []
        for weight, kind, grid_id in zip(weights, kinds, grid_ids):
            if kind == "interior" and grid_id is not None:
                columns.append(grid_id)
                coefficients.append(float(weight))
        return columns, np.asarray(coefficients, dtype=np.float64)

    def build_derivative_correction(
        self,
        coefficients: np.ndarray,
        *,
        axis: int,
        spacing: float,
        derivative_order: int,
    ) -> sp.csr_matrix:
        """Complete truncated centered stencils using a center-local Caunt fit.

        A ghost value in Caunt's construction belongs to a particular stencil
        center.  The same exterior grid point therefore need not have one
        globally shared extrapolation.  This matrix contains only the missing
        ghost contributions; the ordinary centered finite difference supplies
        all interior-stencil contributions.
        """
        if axis not in (-1, -2):
            raise ValueError("axis must be -1 or -2")
        radius = len(coefficients) // 2
        scale = spacing**derivative_order
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for center_iz, center_ix in np.argwhere(self.active):
            center_flat = int(
                np.ravel_multi_index(
                    (int(center_iz), int(center_ix)), (self.nz, self.nx)
                )
            )
            for coefficient_index, coefficient in enumerate(coefficients):
                offset = coefficient_index - radius
                target_iz = int(center_iz + (offset if axis == -2 else 0))
                target_ix = int(center_ix + (offset if axis == -1 else 0))
                if not (0 <= target_iz < self.nz and 0 <= target_ix < self.nx):
                    continue
                if self.active[target_iz, target_ix]:
                    continue
                if not self.ghost[target_iz, target_ix]:
                    raise RuntimeError(
                        "IBM ghost band does not cover a fourth-order stencil "
                        f"at iz={center_iz}, ix={center_ix}"
                    )
                ghost_columns, ghost_values = self._ghost_as_interior_combination(
                    target_iz,
                    target_ix,
                    pressure_constraints=True,
                    center_iz=int(center_iz),
                    center_ix=int(center_ix),
                )
                weight = float(coefficient) / scale
                rows.extend([center_flat] * len(ghost_columns))
                columns.extend(ghost_columns)
                values.extend((weight * ghost_values).tolist())
        nspace = self.nz * self.nx
        return sp.csr_matrix(
            (values, (rows, columns)),
            shape=(nspace, nspace),
            dtype=np.float64,
        )

    def build_extension(self, *, pressure_constraints: bool) -> sp.csr_matrix:
        nspace = self.nz * self.nx
        active_flat = np.flatnonzero(self.active.ravel())
        rows = active_flat.tolist()
        columns = active_flat.tolist()
        values = np.ones(active_flat.size, dtype=np.float64).tolist()
        for flat in np.flatnonzero(self.ghost.ravel()):
            ghost_iz, ghost_ix = np.unravel_index(int(flat), (self.nz, self.nx))
            ghost_columns, ghost_values = self._ghost_as_interior_combination(
                int(ghost_iz),
                int(ghost_ix),
                pressure_constraints=pressure_constraints,
            )
            rows.extend([int(flat)] * len(ghost_columns))
            columns.extend(ghost_columns)
            values.extend(ghost_values.tolist())
        return sp.csr_matrix(
            (values, (rows, columns)),
            shape=(nspace, nspace),
            dtype=np.float64,
        )


def gaussian_surface(
    x: np.ndarray,
    base_depth: float,
    relief: float,
    center: float,
    sigma: float,
) -> np.ndarray:
    return base_depth - relief * np.exp(
        -0.5 * ((x - center) / sigma) ** 2
    )


def gaussian_surface_derivative(
    x: np.ndarray | float,
    relief: float,
    center: float,
    sigma: float,
) -> np.ndarray | float:
    q = (np.asarray(x) - center) / sigma
    return relief * np.exp(-0.5 * q * q) * q / sigma


def gaussian_surface_second_derivative(
    x: np.ndarray | float,
    relief: float,
    center: float,
    sigma: float,
) -> np.ndarray | float:
    q = (np.asarray(x) - center) / sigma
    return (
        relief
        * np.exp(-0.5 * q * q)
        * (1.0 - q * q)
        / (sigma * sigma)
    )


def multigaussian_surface(
    x: np.ndarray,
    base_depth: float,
    relief: float,
    x_min: float,
    width: float,
    center_fractions: np.ndarray,
    amplitude_fractions: np.ndarray,
    sigma_fractions: np.ndarray,
) -> np.ndarray:
    out = np.full_like(x, base_depth, dtype=np.float64)
    for center_fraction, amplitude_fraction, sigma_fraction in zip(
        center_fractions, amplitude_fractions, sigma_fractions
    ):
        center = x_min + width * center_fraction
        sigma = max(width * sigma_fraction, 1.0e-12)
        q = (x - center) / sigma
        out += relief * amplitude_fraction * np.exp(-0.5 * q * q)
    return out


def multigaussian_surface_derivative(
    x: np.ndarray | float,
    relief: float,
    x_min: float,
    width: float,
    center_fractions: np.ndarray,
    amplitude_fractions: np.ndarray,
    sigma_fractions: np.ndarray,
) -> np.ndarray | float:
    x_array = np.asarray(x)
    out = np.zeros_like(x_array, dtype=np.float64)
    for center_fraction, amplitude_fraction, sigma_fraction in zip(
        center_fractions, amplitude_fractions, sigma_fractions
    ):
        center = x_min + width * center_fraction
        sigma = max(width * sigma_fraction, 1.0e-12)
        q = (x_array - center) / sigma
        out += (
            relief
            * amplitude_fraction
            * np.exp(-0.5 * q * q)
            * (-q / sigma)
        )
    if np.isscalar(x):
        return float(out)
    return out


def multigaussian_surface_second_derivative(
    x: np.ndarray | float,
    relief: float,
    x_min: float,
    width: float,
    center_fractions: np.ndarray,
    amplitude_fractions: np.ndarray,
    sigma_fractions: np.ndarray,
) -> np.ndarray | float:
    x_array = np.asarray(x)
    out = np.zeros_like(x_array, dtype=np.float64)
    for center_fraction, amplitude_fraction, sigma_fraction in zip(
        center_fractions, amplitude_fractions, sigma_fractions
    ):
        center = x_min + width * center_fraction
        sigma = max(width * sigma_fraction, 1.0e-12)
        q = (x_array - center) / sigma
        out += (
            relief
            * amplitude_fraction
            * np.exp(-0.5 * q * q)
            * (q * q - 1.0)
            / (sigma * sigma)
        )
    if np.isscalar(x):
        return float(out)
    return out


def _closest_surface_point(
    xg: float,
    zg: float,
    xmin: float,
    xmax: float,
    base_depth: float,
    relief: float,
    center: float,
    sigma: float,
) -> tuple[float, float]:
    xs = float(np.clip(xg, xmin, xmax))
    for _ in range(20):
        hs = float(
            gaussian_surface(
                np.asarray([xs]), base_depth, relief, center, sigma
            )[0]
        )
        dh = float(
            gaussian_surface_derivative(xs, relief, center, sigma)
        )
        d2h = float(
            gaussian_surface_second_derivative(xs, relief, center, sigma)
        )
        value = (xs - xg) + (hs - zg) * dh
        derivative = 1.0 + dh * dh + (hs - zg) * d2h
        if abs(derivative) < 1.0e-12:
            break
        step = value / derivative
        xs_new = float(np.clip(xs - step, xmin, xmax))
        if abs(xs_new - xs) < 1.0e-10:
            xs = xs_new
            break
        xs = xs_new
    hs = float(
        gaussian_surface(
            np.asarray([xs]), base_depth, relief, center, sigma
        )[0]
    )
    return xs, hs


def _closest_parametric_surface_point(
    xg: float,
    zg: float,
    xmin: float,
    xmax: float,
    surface,
    derivative,
    second_derivative,
) -> tuple[float, float]:
    xs = float(np.clip(xg, xmin, xmax))
    for _ in range(25):
        hs = float(surface(xs))
        dh = float(derivative(xs))
        d2h = float(second_derivative(xs))
        value = (xs - xg) + (hs - zg) * dh
        slope = 1.0 + dh * dh + (hs - zg) * d2h
        if abs(slope) < 1.0e-12:
            break
        xs_new = float(np.clip(xs - value / slope, xmin, xmax))
        if abs(xs_new - xs) < 1.0e-10:
            xs = xs_new
            break
        xs = xs_new
    return xs, float(surface(xs))


def build_parametric_immersed_topography(
    grid: Grid,
    x_coordinates: np.ndarray,
    surface,
    derivative,
    second_derivative,
    ghost_band_cells: int = 2,
    support_radius_initial_cells: float = 2.5,
    support_radius_max_cells: float = 8.0,
    support_radius_grow: float = 1.15,
    eta_cutoff_cells: float = 0.5,
    surface_representation: str = "cubic_spline",
    pressure_closure: str = "taylor",
) -> ImmersedTopography:
    del derivative, second_derivative
    if grid.order != 4:
        raise ValueError("Caunt Taylor IBM is implemented for fourth-order space")
    if len(x_coordinates) != grid.nx:
        raise ValueError("x_coordinates length must match grid.nx")
    z_coordinates = grid.z
    surface_depth = np.asarray(surface(x_coordinates), dtype=np.float64)
    active = z_coordinates[:, None] > surface_depth[None, :] + 1.0e-10
    if np.any(~np.any(active, axis=0)):
        raise ValueError("some columns contain no active point below topography")
    ghost = _ghost_mask(active, int(ghost_band_cells))
    builder = _TaylorGhostBuilder(
        grid,
        np.asarray(x_coordinates, dtype=np.float64),
        surface_depth,
        active,
        ghost,
        support_radius_initial_cells=support_radius_initial_cells,
        support_radius_max_cells=support_radius_max_cells,
        support_radius_grow=support_radius_grow,
        eta_cutoff_cells=eta_cutoff_cells,
        surface_representation=surface_representation,
        pressure_closure=pressure_closure,
    )
    extension = builder.build_extension(pressure_constraints=True)
    coefficient_extension = builder.build_extension(pressure_constraints=False)
    dx_correction = builder.build_derivative_correction(
        D1_COEFFS[grid.order],
        axis=-1,
        spacing=grid.dx,
        derivative_order=1,
    )
    dz_correction = builder.build_derivative_correction(
        D1_COEFFS[grid.order],
        axis=-2,
        spacing=grid.dz,
        derivative_order=1,
    )
    dxx_correction = builder.build_derivative_correction(
        D2_COEFFS[grid.order],
        axis=-1,
        spacing=grid.dx,
        derivative_order=2,
    )
    dzz_correction = builder.build_derivative_correction(
        D2_COEFFS[grid.order],
        axis=-2,
        spacing=grid.dz,
        derivative_order=2,
    )
    return ImmersedTopography(
        surface_depth=surface_depth,
        active=active,
        ghost=ghost,
        extension=extension,
        coefficient_extension=coefficient_extension,
        dx_correction=dx_correction,
        dz_correction=dz_correction,
        dxx_correction=dxx_correction,
        dzz_correction=dzz_correction,
        x_coordinates=x_coordinates.copy(),
        z_coordinates=z_coordinates.copy(),
        ibm_order=1 if pressure_closure == "dirichlet_mirror" else 4,
    )


def build_multigaussian_immersed_topography(
    grid: Grid,
    x_coordinates: np.ndarray,
    base_depth: float,
    relief: float,
    center_fractions: np.ndarray | None = None,
    amplitude_fractions: np.ndarray | None = None,
    sigma_fractions: np.ndarray | None = None,
    ghost_band_cells: int = 2,
    support_radius_initial_cells: float = 2.5,
    support_radius_max_cells: float = 8.0,
    support_radius_grow: float = 1.15,
    eta_cutoff_cells: float = 0.5,
    reference_x_min: float | None = None,
    reference_width: float | None = None,
) -> ImmersedTopography:
    if center_fractions is None:
        center_fractions = np.asarray([0.12, 0.28, 0.45, 0.62, 0.80, 0.92])
    if amplitude_fractions is None:
        amplitude_fractions = np.asarray(
            [-0.75, 0.95, -1.10, 0.85, -0.90, 0.65]
        )
    if sigma_fractions is None:
        sigma_fractions = np.asarray(
            [0.060, 0.080, 0.100, 0.080, 0.090, 0.055]
        )
    center_fractions = np.asarray(center_fractions, dtype=np.float64)
    amplitude_fractions = np.asarray(amplitude_fractions, dtype=np.float64)
    sigma_fractions = np.asarray(sigma_fractions, dtype=np.float64)
    if not (
        len(center_fractions)
        == len(amplitude_fractions)
        == len(sigma_fractions)
    ):
        raise ValueError("topography component arrays must have equal length")
    x_min = float(x_coordinates[0]) if reference_x_min is None else float(reference_x_min)
    width = (
        float(x_coordinates[-1] - x_coordinates[0])
        if reference_width is None
        else float(reference_width)
    )
    if width <= 0.0:
        raise ValueError("reference_width must be positive")
    x_max = x_min + width

    def surface(x):
        x = np.asarray(x, dtype=np.float64)
        return multigaussian_surface(
            np.clip(x, x_min, x_max),
            base_depth,
            relief,
            x_min,
            width,
            center_fractions,
            amplitude_fractions,
            sigma_fractions,
        )

    def first(x):
        x = np.asarray(x, dtype=np.float64)
        derivative = multigaussian_surface_derivative(
            np.clip(x, x_min, x_max),
            relief,
            x_min,
            width,
            center_fractions,
            amplitude_fractions,
            sigma_fractions,
        )
        return np.where((x >= x_min) & (x <= x_max), derivative, 0.0)

    def second(x):
        x = np.asarray(x, dtype=np.float64)
        derivative = multigaussian_surface_second_derivative(
            np.clip(x, x_min, x_max),
            relief,
            x_min,
            width,
            center_fractions,
            amplitude_fractions,
            sigma_fractions,
        )
        return np.where((x >= x_min) & (x <= x_max), derivative, 0.0)

    return build_parametric_immersed_topography(
        grid,
        x_coordinates,
        surface,
        first,
        second,
        ghost_band_cells=ghost_band_cells,
        support_radius_initial_cells=support_radius_initial_cells,
        support_radius_max_cells=support_radius_max_cells,
        support_radius_grow=support_radius_grow,
        eta_cutoff_cells=eta_cutoff_cells,
    )


def build_gaussian_immersed_topography(
    grid: Grid,
    x_coordinates: np.ndarray,
    base_depth: float,
    relief: float,
    center: float,
    sigma: float,
    ghost_band_cells: int = 2,
    support_radius_initial_cells: float = 2.5,
    support_radius_max_cells: float = 8.0,
    support_radius_grow: float = 1.15,
    eta_cutoff_cells: float = 0.5,
    reference_x_min: float | None = None,
    reference_width: float | None = None,
) -> ImmersedTopography:
    x_min = (
        float(x_coordinates[0])
        if reference_x_min is None
        else float(reference_x_min)
    )
    x_max = (
        float(x_coordinates[-1])
        if reference_width is None
        else x_min + float(reference_width)
    )
    if x_max <= x_min:
        raise ValueError("reference_width must be positive")

    def surface(x):
        x = np.asarray(x, dtype=np.float64)
        return gaussian_surface(
            np.clip(x, x_min, x_max),
            base_depth,
            relief,
            center,
            sigma,
        )

    def first(x):
        x = np.asarray(x, dtype=np.float64)
        derivative = gaussian_surface_derivative(
            np.clip(x, x_min, x_max), relief, center, sigma
        )
        return np.where((x >= x_min) & (x <= x_max), derivative, 0.0)

    def second(x):
        x = np.asarray(x, dtype=np.float64)
        derivative = gaussian_surface_second_derivative(
            np.clip(x, x_min, x_max), relief, center, sigma
        )
        return np.where((x >= x_min) & (x <= x_max), derivative, 0.0)

    return build_parametric_immersed_topography(
        grid,
        x_coordinates,
        surface,
        first,
        second,
        ghost_band_cells=ghost_band_cells,
        support_radius_initial_cells=support_radius_initial_cells,
        support_radius_max_cells=support_radius_max_cells,
        support_radius_grow=support_radius_grow,
        eta_cutoff_cells=eta_cutoff_cells,
    )


def ibm4_polynomial_extension_test(
    dx: float = 10.0,
    dz: float = 10.0,
    surface_representation: str = "cubic_spline",
) -> dict[str, float | str]:
    """Check exact reproduction of admissible fourth-order Taylor fields."""
    grid = Grid(nx=41, nz=41, nt=2, dx=dx, dz=dz, dt=1.0e-3, order=4)
    x_coordinates = (np.arange(grid.nx, dtype=np.float64) - 4.0) * grid.dx
    slope = 0.35
    intercept = 7.0 * grid.dz

    def surface(x):
        return intercept + slope * np.asarray(x, dtype=np.float64)

    def first(x):
        return np.zeros_like(np.asarray(x, dtype=np.float64)) + slope

    def second(x):
        return np.zeros_like(np.asarray(x, dtype=np.float64))

    geometry = build_parametric_immersed_topography(
        grid,
        x_coordinates,
        surface,
        first,
        second,
        surface_representation=surface_representation,
    )
    x_grid = np.broadcast_to(x_coordinates[None, :], geometry.active.shape)
    z_grid = np.broadcast_to(grid.z[:, None], geometry.active.shape)
    scale = min(grid.dx, grid.dz)
    x_scaled = x_grid / scale
    z_scaled = z_grid / scale
    normal_coordinate = (z_grid - surface(x_grid)) / scale

    pressure_errors: list[float] = []
    for power in (1, 3):
        exact = normal_coordinate**power
        interior = np.where(geometry.active, exact, 0.0)
        extended = apply_extension(geometry, interior)
        pressure_errors.append(
            float(np.max(np.abs(extended[geometry.ghost] - exact[geometry.ghost])))
        )

    coefficient_exact = (
        1.0
        + 1.0e-2 * x_scaled
        + 2.0e-2 * z_scaled
        + 1.0e-4 * x_scaled * z_scaled
        + 2.0e-7 * x_scaled * x_scaled * z_scaled
    )
    coefficient_interior = np.where(geometry.active, coefficient_exact, 0.0)
    coefficient_extended = apply_coefficient_extension(
        geometry, coefficient_interior
    )
    coefficient_error = float(
        np.max(
            np.abs(
                coefficient_extended[geometry.ghost]
                - coefficient_exact[geometry.ghost]
            )
        )
    )
    return {
        "pressure_linear_max_abs_error": pressure_errors[0],
        "pressure_cubic_max_abs_error": pressure_errors[1],
        "coefficient_polynomial_max_abs_error": coefficient_error,
        "ghost_points": int(np.count_nonzero(geometry.ghost)),
        "surface_representation": surface_representation,
    }


def apply_extension(
    geometry: ImmersedTopography,
    field: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        geometry.extension @ field.ravel(), dtype=np.float64
    ).reshape(field.shape)


def apply_coefficient_extension(
    geometry: ImmersedTopography,
    field: np.ndarray,
) -> np.ndarray:
    return np.asarray(
        geometry.coefficient_extension @ field.ravel(), dtype=np.float64
    ).reshape(field.shape)


def apply_extension_transpose(
    geometry: ImmersedTopography,
    field: np.ndarray,
) -> np.ndarray:
    result = np.asarray(
        geometry.extension.T @ field.ravel(), dtype=np.float64
    ).reshape(field.shape)
    result[~geometry.active] = 0.0
    return result


def _apply_center_local_derivative(
    geometry: ImmersedTopography,
    field: np.ndarray,
    grid: Grid,
    *,
    axis: int,
    derivative_order: int,
) -> np.ndarray:
    active_field = np.where(geometry.active, field, 0.0)
    if axis == -1:
        spacing = grid.dx
        correction = (
            geometry.dx_correction
            if derivative_order == 1
            else geometry.dxx_correction
        )
    elif axis == -2:
        spacing = grid.dz
        correction = (
            geometry.dz_correction
            if derivative_order == 1
            else geometry.dzz_correction
        )
    else:
        raise ValueError("axis must be -1 or -2")
    if derivative_order == 1:
        base = d1(active_field, axis, spacing, grid.order, mode="constant")
    elif derivative_order == 2:
        base = d2(active_field, axis, spacing, grid.order, mode="constant")
    else:
        raise ValueError("derivative_order must be 1 or 2")
    return base + np.asarray(
        correction @ active_field.ravel(), dtype=np.float64
    ).reshape(field.shape)


def _apply_center_local_derivative_transpose(
    geometry: ImmersedTopography,
    adjoint: np.ndarray,
    grid: Grid,
    *,
    axis: int,
    derivative_order: int,
) -> np.ndarray:
    if axis == -1:
        spacing = grid.dx
        correction = (
            geometry.dx_correction
            if derivative_order == 1
            else geometry.dxx_correction
        )
    elif axis == -2:
        spacing = grid.dz
        correction = (
            geometry.dz_correction
            if derivative_order == 1
            else geometry.dzz_correction
        )
    else:
        raise ValueError("axis must be -1 or -2")
    coefficients = (
        D1_COEFFS[grid.order]
        if derivative_order == 1
        else D2_COEFFS[grid.order]
    )
    base = correlate1d(
        adjoint,
        coefficients[::-1],
        axis=axis,
        mode="constant",
        cval=0.0,
    ) / spacing**derivative_order
    result = base + np.asarray(
        correction.T @ adjoint.ravel(), dtype=np.float64
    ).reshape(adjoint.shape)
    result[~geometry.active] = 0.0
    return result


def _cpml_active_mask(model: Model, axis: int) -> np.ndarray:
    if model.cpml is None:
        raise ValueError("topographic propagation requires CPML coefficients")
    if axis == -1:
        return (np.abs(model.cpml.a_x) > 0.0) | (
            np.abs(model.cpml.kappa_x - 1.0) > 0.0
        )
    if axis == -2:
        return (np.abs(model.cpml.a_z) > 0.0) | (
            np.abs(model.cpml.kappa_z - 1.0) > 0.0
        )
    raise ValueError("axis must be -1 or -2")


def _cpml_axis_coefficients(
    model: Model,
    axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the convolution and decay coefficients for one CPML axis.

    The direct-D2 four-memory formulation below is the kappa=1 form of the
    second-order acoustic CPML.  Keeping this restriction explicit avoids
    silently mixing the kappa-scaled and unscaled auxiliary equations.
    """
    if model.cpml is None:
        raise ValueError("CPML coefficients are required")
    if model.cpml.kappa_max != 1.0:
        raise ValueError(
            "the topographic direct-D2 CPML currently requires "
            "cpml_kappa_max=1.0"
        )
    if axis == -1:
        return model.cpml.a_x, model.cpml.b_x
    if axis == -2:
        return model.cpml.a_z, model.cpml.b_z
    raise ValueError("axis must be -1 or -2")


def _topography_cpml_axis_forward(
    p: np.ndarray,
    memory_first: np.ndarray,
    memory_second: np.ndarray,
    grid: Grid,
    model: Model,
    geometry: ImmersedTopography,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply one direct-D2 CPML axis with two convolution memories."""
    acoef, bcoef = _cpml_axis_coefficients(model, axis)
    cpml_active = np.broadcast_to(_cpml_active_mask(model, axis), p.shape)
    memory_active = geometry.active & cpml_active

    raw_first = _apply_center_local_derivative(
        geometry, p, grid, axis=axis, derivative_order=1
    )
    memory_first_new = memory_active * (
        bcoef * memory_first + acoef * raw_first
    )
    stretched_first = raw_first + memory_first_new

    raw_second = _apply_center_local_derivative(
        geometry, p, grid, axis=axis, derivative_order=2
    )
    memory_first_derivative = _apply_center_local_derivative(
        geometry,
        memory_first_new,
        grid,
        axis=axis,
        derivative_order=1,
    )
    second_driver = raw_second + memory_first_derivative
    memory_second_new = memory_active * (
        bcoef * memory_second + acoef * second_driver
    )
    stretched_second = second_driver + memory_second_new
    return (
        stretched_second,
        stretched_first,
        memory_first_new,
        memory_second_new,
    )


def _topography_cpml_axis_transpose(
    adj_second: np.ndarray,
    adj_first: np.ndarray,
    adj_memory_first_new: np.ndarray,
    adj_memory_second_new: np.ndarray,
    grid: Grid,
    model: Model,
    geometry: ImmersedTopography,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact transpose of :func:`_topography_cpml_axis_forward`."""
    acoef, bcoef = _cpml_axis_coefficients(model, axis)
    cpml_active = np.broadcast_to(
        _cpml_active_mask(model, axis), adj_second.shape
    )
    memory_active = geometry.active & cpml_active

    # stretched_second = second_driver + memory_second_new
    adj_memory_second_total = memory_active * (
        adj_second + adj_memory_second_new
    )
    adj_second_driver = adj_second + acoef * adj_memory_second_total
    adj_memory_second_old = bcoef * adj_memory_second_total

    # second_driver = D2(p) + D1(memory_first_new)
    adj_p = _apply_center_local_derivative_transpose(
        geometry,
        adj_second_driver,
        grid,
        axis=axis,
        derivative_order=2,
    )
    adj_memory_first_total = _apply_center_local_derivative_transpose(
        geometry,
        adj_second_driver,
        grid,
        axis=axis,
        derivative_order=1,
    )

    # stretched_first = D1(p) + memory_first_new
    adj_p += _apply_center_local_derivative_transpose(
        geometry,
        adj_first,
        grid,
        axis=axis,
        derivative_order=1,
    )
    adj_memory_first_total += adj_first + adj_memory_first_new

    # memory_first_new = mask * (b*old + a*D1(p))
    adj_memory_first_total *= memory_active
    adj_memory_first_old = bcoef * adj_memory_first_total
    adj_p += _apply_center_local_derivative_transpose(
        geometry,
        acoef * adj_memory_first_total,
        grid,
        axis=axis,
        derivative_order=1,
    )
    return adj_p, adj_memory_first_old, adj_memory_second_old


def topography_spatial_forward(
    p: np.ndarray,
    memory: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    geometry: ImmersedTopography,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Memory]:
    if model.cpml is None:
        base_px = _apply_center_local_derivative(
            geometry, p, grid, axis=-1, derivative_order=1
        )
        base_pz = _apply_center_local_derivative(
            geometry, p, grid, axis=-2, derivative_order=1
        )
        base_pxx = _apply_center_local_derivative(
            geometry, p, grid, axis=-1, derivative_order=2
        )
        base_pzz = _apply_center_local_derivative(
            geometry, p, grid, axis=-2, derivative_order=2
        )
        spatial = (
            base_pxx + base_pzz + gx * base_px + gz * base_pz
        ) * geometry.active
        return spatial, base_px, base_pz, memory

    pxx, px, mem_px, mem_pxx = _topography_cpml_axis_forward(
        p,
        memory["px"],
        memory["pxx"],
        grid,
        model,
        geometry,
        axis=-1,
    )
    pzz, pz, mem_pz, mem_pzz = _topography_cpml_axis_forward(
        p,
        memory["pz"],
        memory["pzz"],
        grid,
        model,
        geometry,
        axis=-2,
    )
    spatial = (
        pxx + pzz + gx * px + gz * pz
    ) * geometry.active
    return spatial, px, pz, {
        "px": mem_px,
        "pxx": mem_pxx,
        "pz": mem_pz,
        "pzz": mem_pzz,
    }


def topography_spatial_transpose(
    adj_spatial: np.ndarray,
    adj_memory_new: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    geometry: ImmersedTopography,
) -> tuple[np.ndarray, Memory]:
    adj_spatial = adj_spatial * geometry.active
    if model.cpml is None:
        adj_base = _apply_center_local_derivative_transpose(
            geometry,
            gx * adj_spatial,
            grid,
            axis=-1,
            derivative_order=1,
        )
        adj_base += _apply_center_local_derivative_transpose(
            geometry, adj_spatial, grid, axis=-1, derivative_order=2
        )
        adj_base += _apply_center_local_derivative_transpose(
            geometry,
            gz * adj_spatial,
            grid,
            axis=-2,
            derivative_order=1,
        )
        adj_base += _apply_center_local_derivative_transpose(
            geometry, adj_spatial, grid, axis=-2, derivative_order=2
        )
        return adj_base, adj_memory_new

    adj_x, adj_mem_px, adj_mem_pxx = _topography_cpml_axis_transpose(
        adj_spatial,
        gx * adj_spatial,
        adj_memory_new["px"],
        adj_memory_new["pxx"],
        grid,
        model,
        geometry,
        axis=-1,
    )
    adj_z, adj_mem_pz, adj_mem_pzz = _topography_cpml_axis_transpose(
        adj_spatial,
        gz * adj_spatial,
        adj_memory_new["pz"],
        adj_memory_new["pzz"],
        grid,
        model,
        geometry,
        axis=-2,
    )
    return adj_x + adj_z, {
        "px": adj_mem_px,
        "pxx": adj_mem_pxx,
        "pz": adj_mem_pz,
        "pzz": adj_mem_pzz,
    }


def topography_forward_step(
    p_prev: np.ndarray,
    p_curr: np.ndarray,
    memory: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    geometry: ImmersedTopography,
    source: np.ndarray | None = None,
) -> tuple[np.ndarray, Memory, np.ndarray, np.ndarray]:
    spatial, px, pz, memory_new = topography_spatial_forward(
        p_curr, memory, grid, model, gx, gz, geometry
    )
    rhs = model.velocity * model.velocity * spatial
    if source is not None:
        rhs = rhs + source
    if model.cpml is None:
        half = 0.5 * (model.sigmax + model.sigmaz) * grid.dt
    else:
        half = 0.0
    p_next = geometry.active * (
        2.0 * p_curr
        - (1.0 - half) * p_prev
        + grid.dt * grid.dt * rhs
    ) / (1.0 + half)
    return p_next, memory_new, px, pz


def topography_forward_step_transpose(
    adj_output_curr: np.ndarray,
    adj_output_next: np.ndarray,
    adj_memory_new: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    geometry: ImmersedTopography,
) -> tuple[np.ndarray, np.ndarray, Memory, np.ndarray]:
    if model.cpml is None:
        half = 0.5 * (model.sigmax + model.sigmaz) * grid.dt
    else:
        half = 0.0
    q = adj_output_next * geometry.active / (1.0 + half)
    adj_spatial = (
        grid.dt * grid.dt * model.velocity * model.velocity * q
    )
    adj_from_spatial, adj_memory_old = topography_spatial_transpose(
        adj_spatial,
        adj_memory_new,
        grid,
        model,
        gx,
        gz,
        geometry,
    )
    adj_p_prev = -(1.0 - half) * q
    adj_p_curr = (
        geometry.active * adj_output_curr
        + 2.0 * q
        + adj_from_spatial
    )
    return adj_p_prev, adj_p_curr, adj_memory_old, adj_spatial


def forward_shot_topography_cpml(
    grid: Grid,
    model: Model,
    mx: np.ndarray,
    mz: np.ndarray,
    shot: Shot,
    receivers: np.ndarray,
    geometry: ImmersedTopography,
    store_derivatives: bool = False,
    wavefield_dtype: np.dtype | type = np.float32,
    checkpoint_interval: int | None = None,
) -> FreeSurfaceRecord:
    if not geometry.active[shot.iz, shot.ix]:
        raise ValueError("source must be below the topographic surface")
    if np.any(~geometry.active[receivers[:, 0], receivers[:, 1]]):
        raise ValueError("receivers must be below the topographic surface")
    use_checkpoints = checkpoint_interval is not None and checkpoint_interval > 0
    if checkpoint_interval is not None and checkpoint_interval < 0:
        raise ValueError("checkpoint_interval must be non-negative")
    if store_derivatives and use_checkpoints:
        raise ValueError(
            "store_derivatives and checkpoint_interval cannot be enabled together"
        )
    derivative_dtype = np.dtype(wavefield_dtype)
    gx = model.gx - 2.0 * mx
    gz = model.gz - 2.0 * mz
    p_prev = np.zeros((grid.nz, grid.nx), dtype=np.float64)
    p_curr = np.zeros_like(p_prev)
    memory = _zero_memory(grid)
    data = np.zeros((grid.nt, len(receivers)), dtype=np.float64)
    px_store = (
        np.zeros((grid.nt, grid.nz, grid.nx), dtype=wavefield_dtype)
        if store_derivatives
        else None
    )
    pz_store = (
        np.zeros((grid.nt, grid.nz, grid.nx), dtype=wavefield_dtype)
        if store_derivatives
        else None
    )
    checkpoints: list[ForwardCheckpoint] = []
    rz_idx = receivers[:, 0]
    rx_idx = receivers[:, 1]
    for it in range(grid.nt):
        if use_checkpoints and it % int(checkpoint_interval) == 0:
            checkpoints.append(
                ForwardCheckpoint(
                    time_index=it,
                    p_prev=p_prev.copy(),
                    p_curr=p_curr.copy(),
                    memory={key: value.copy() for key, value in memory.items()},
                )
            )
        data[it] = p_curr[rz_idx, rx_idx]
        source = np.zeros_like(p_curr)
        source[shot.iz, shot.ix] = (
            model.velocity[shot.iz, shot.ix] ** 2
            * shot.scale
            * shot.wavelet[it]
        )
        p_next, memory, px, pz = topography_forward_step(
            p_prev,
            p_curr,
            memory,
            grid,
            model,
            gx,
            gz,
            geometry,
            source,
        )
        if store_derivatives:
            px_store[it] = px
            pz_store[it] = pz
        p_prev, p_curr = p_curr, p_next
    return FreeSurfaceRecord(
        data=data,
        px=px_store,
        pz=pz_store,
        checkpoints=tuple(checkpoints) if use_checkpoints else None,
        checkpoint_interval=(int(checkpoint_interval) if use_checkpoints else None),
        derivative_dtype=(
            derivative_dtype.str
            if store_derivatives or use_checkpoints
            else None
        ),
        shot=shot if use_checkpoints else None,
    )


def _recompute_checkpoint_block(
    grid: Grid,
    model: Model,
    mx: np.ndarray,
    mz: np.ndarray,
    shot: Shot,
    geometry: ImmersedTopography,
    checkpoint: ForwardCheckpoint,
    stop_time_index: int,
    derivative_dtype: np.dtype | type,
) -> tuple[np.ndarray, np.ndarray]:
    """Exactly replay one forward block and return its stretched derivatives."""
    start = int(checkpoint.time_index)
    stop = int(stop_time_index)
    if not (0 <= start < stop <= grid.nt):
        raise ValueError("invalid checkpoint replay interval")
    gx = model.gx - 2.0 * mx
    gz = model.gz - 2.0 * mz
    p_prev = checkpoint.p_prev
    p_curr = checkpoint.p_curr
    memory = checkpoint.memory
    block_length = stop - start
    px_block = np.empty(
        (block_length, grid.nz, grid.nx), dtype=derivative_dtype
    )
    pz_block = np.empty_like(px_block)
    for local_index, it in enumerate(range(start, stop)):
        source = np.zeros_like(p_curr)
        source[shot.iz, shot.ix] = (
            model.velocity[shot.iz, shot.ix] ** 2
            * shot.scale
            * shot.wavelet[it]
        )
        p_next, memory, px, pz = topography_forward_step(
            p_prev,
            p_curr,
            memory,
            grid,
            model,
            gx,
            gz,
            geometry,
            source,
        )
        px_block[local_index] = px
        pz_block[local_index] = pz
        p_prev, p_curr = p_curr, p_next
    return px_block, pz_block


def gradient_shot_topography_cpml(
    grid: Grid,
    model: Model,
    mx: np.ndarray,
    mz: np.ndarray,
    forward: FreeSurfaceRecord,
    receivers: np.ndarray,
    residual: np.ndarray,
    geometry: ImmersedTopography,
) -> tuple[np.ndarray, np.ndarray]:
    has_full_history = forward.px is not None and forward.pz is not None
    has_checkpoints = (
        forward.checkpoints is not None
        and forward.checkpoint_interval is not None
        and forward.checkpoint_interval > 0
    )
    if not has_full_history and not has_checkpoints:
        raise ValueError(
            "forward stretched derivatives or exact checkpoints are required"
        )
    if has_full_history and has_checkpoints:
        raise ValueError("forward record cannot contain both histories and checkpoints")
    gx = model.gx - 2.0 * mx
    gz = model.gz - 2.0 * mz
    adj_memory = _zero_memory(grid)
    adj_output_curr = np.zeros((grid.nz, grid.nx), dtype=np.float64)
    adj_output_next = np.zeros_like(adj_output_curr)
    grad_mx = np.zeros_like(adj_output_curr)
    grad_mz = np.zeros_like(adj_output_curr)

    def inject(it: int) -> np.ndarray:
        out = np.zeros_like(adj_output_curr)
        np.add.at(
            out,
            (receivers[:, 0], receivers[:, 1]),
            -grid.dt * residual[it],
        )
        return out

    adj_output_curr += inject(grid.nt - 1)

    def reverse_one_step(
        it: int,
        px: np.ndarray,
        pz: np.ndarray,
    ) -> None:
        nonlocal adj_output_curr, adj_output_next, adj_memory, grad_mx, grad_mz
        adj_p_prev, adj_p_curr, adj_memory, adj_spatial = (
            topography_forward_step_transpose(
                adj_output_curr,
                adj_output_next,
                adj_memory,
                grid,
                model,
                gx,
                gz,
                geometry,
            )
        )
        grad_mx += adj_spatial * np.asarray(px, dtype=np.float64)
        grad_mz += adj_spatial * np.asarray(pz, dtype=np.float64)
        if it > 0:
            adj_output_curr = adj_p_prev + inject(it - 1)
            adj_output_next = adj_p_curr

    if has_full_history:
        assert forward.px is not None and forward.pz is not None
        for it in range(grid.nt - 1, -1, -1):
            reverse_one_step(it, forward.px[it], forward.pz[it])
    else:
        assert forward.checkpoints is not None
        if forward.shot is None:
            raise ValueError("checkpoint record is missing its source definition")
        expected_times = tuple(
            range(0, grid.nt, int(forward.checkpoint_interval))
        )
        actual_times = tuple(item.time_index for item in forward.checkpoints)
        if actual_times != expected_times:
            raise ValueError("forward checkpoint time indices are incomplete")
        replay_dtype = np.dtype(forward.derivative_dtype or np.float32)
        for checkpoint_index in range(len(forward.checkpoints) - 1, -1, -1):
            checkpoint = forward.checkpoints[checkpoint_index]
            stop = (
                forward.checkpoints[checkpoint_index + 1].time_index
                if checkpoint_index + 1 < len(forward.checkpoints)
                else grid.nt
            )
            px_block, pz_block = _recompute_checkpoint_block(
                grid,
                model,
                mx,
                mz,
                shot=forward.shot,
                geometry=geometry,
                checkpoint=checkpoint,
                stop_time_index=stop,
                derivative_dtype=replay_dtype,
            )
            for it in range(stop - 1, checkpoint.time_index - 1, -1):
                local_index = it - checkpoint.time_index
                reverse_one_step(it, px_block[local_index], pz_block[local_index])
            del px_block, pz_block
    grad_mx[~geometry.active] = 0.0
    grad_mz[~geometry.active] = 0.0
    return -2.0 * grad_mx, -2.0 * grad_mz


def topography_checkpoint_reconstruction_test(
    grid: Grid,
    model: Model,
    geometry: ImmersedTopography,
    checkpoint_interval: int = 11,
    seed: int = 20260720,
) -> dict[str, float | int | bool]:
    """Require bitwise derivative and gradient equality after checkpoint replay."""
    if not 0 < checkpoint_interval < grid.nt:
        raise ValueError("checkpoint reconstruction test needs 0 < interval < nt")
    rng = np.random.default_rng(seed)
    active = geometry.active
    first_active = np.argmax(active, axis=0)
    source_ix = grid.nx // 2
    source_iz = int(first_active[source_ix] + 1)
    if source_iz >= grid.nz:
        source_iz = int(first_active[source_ix])
    fpeak = min(12.0, 0.08 / grid.dt)
    delay = min(0.04, 0.25 * (grid.nt - 1) * grid.dt)
    phase = np.pi * fpeak * (grid.t - delay)
    wavelet = (1.0 - 2.0 * phase * phase) * np.exp(-phase * phase)
    shot = Shot(iz=source_iz, ix=source_ix, wavelet=wavelet)
    receiver_ix = np.unique(
        np.rint(np.linspace(2, grid.nx - 3, min(9, grid.nx - 4))).astype(
            np.int64
        )
    )
    receiver_iz = first_active[receiver_ix] + 1
    receiver_iz = np.minimum(receiver_iz, grid.nz - 1)
    receivers = np.column_stack([receiver_iz, receiver_ix]).astype(np.int64)
    mx = np.zeros(active.shape, dtype=np.float64)
    mz = np.zeros_like(mx)
    mx[active] = 2.0e-4 * rng.normal(size=np.count_nonzero(active))
    mz[active] = 2.0e-4 * rng.normal(size=np.count_nonzero(active))

    full = forward_shot_topography_cpml(
        grid,
        model,
        mx,
        mz,
        shot,
        receivers,
        geometry,
        store_derivatives=True,
        wavefield_dtype=np.float32,
    )
    checkpointed = forward_shot_topography_cpml(
        grid,
        model,
        mx,
        mz,
        shot,
        receivers,
        geometry,
        wavefield_dtype=np.float32,
        checkpoint_interval=checkpoint_interval,
    )
    if full.px is None or full.pz is None or checkpointed.checkpoints is None:
        raise RuntimeError("checkpoint reconstruction test setup failed")

    px_max_abs_difference = 0.0
    pz_max_abs_difference = 0.0
    px_bitwise_equal = True
    pz_bitwise_equal = True
    maximum_block_length = 0
    for checkpoint_index, checkpoint in enumerate(checkpointed.checkpoints):
        stop = (
            checkpointed.checkpoints[checkpoint_index + 1].time_index
            if checkpoint_index + 1 < len(checkpointed.checkpoints)
            else grid.nt
        )
        px_block, pz_block = _recompute_checkpoint_block(
            grid,
            model,
            mx,
            mz,
            shot,
            geometry,
            checkpoint,
            stop,
            np.float32,
        )
        expected_px = full.px[checkpoint.time_index : stop]
        expected_pz = full.pz[checkpoint.time_index : stop]
        px_max_abs_difference = max(
            px_max_abs_difference,
            float(np.max(np.abs(px_block - expected_px))),
        )
        pz_max_abs_difference = max(
            pz_max_abs_difference,
            float(np.max(np.abs(pz_block - expected_pz))),
        )
        px_bitwise_equal = px_bitwise_equal and np.array_equal(
            px_block, expected_px
        )
        pz_bitwise_equal = pz_bitwise_equal and np.array_equal(
            pz_block, expected_pz
        )
        maximum_block_length = max(maximum_block_length, stop - checkpoint.time_index)

    residual = rng.normal(size=full.data.shape)
    full_gx, full_gz = gradient_shot_topography_cpml(
        grid, model, mx, mz, full, receivers, residual, geometry
    )
    checkpoint_gx, checkpoint_gz = gradient_shot_topography_cpml(
        grid, model, mx, mz, checkpointed, receivers, residual, geometry
    )
    gradient_x_max_abs_difference = float(
        np.max(np.abs(full_gx - checkpoint_gx))
    )
    gradient_z_max_abs_difference = float(
        np.max(np.abs(full_gz - checkpoint_gz))
    )
    data_max_abs_difference = float(
        np.max(np.abs(full.data - checkpointed.data))
    )
    full_history_bytes = int(full.px.nbytes + full.pz.nbytes)
    checkpoint_state_bytes = int(
        sum(
            item.p_prev.nbytes
            + item.p_curr.nbytes
            + sum(value.nbytes for value in item.memory.values())
            for item in checkpointed.checkpoints
        )
    )
    replay_block_bytes = int(
        maximum_block_length
        * grid.nz
        * grid.nx
        * 2
        * np.dtype(np.float32).itemsize
    )
    checkpoint_peak_bytes = checkpoint_state_bytes + replay_block_bytes
    return {
        "checkpoint_interval": int(checkpoint_interval),
        "checkpoint_count": int(len(checkpointed.checkpoints)),
        "data_max_abs_difference": data_max_abs_difference,
        "data_bitwise_equal": bool(np.array_equal(full.data, checkpointed.data)),
        "px_max_abs_difference": px_max_abs_difference,
        "px_bitwise_equal": bool(px_bitwise_equal),
        "pz_max_abs_difference": pz_max_abs_difference,
        "pz_bitwise_equal": bool(pz_bitwise_equal),
        "gradient_x_max_abs_difference": gradient_x_max_abs_difference,
        "gradient_x_bitwise_equal": bool(np.array_equal(full_gx, checkpoint_gx)),
        "gradient_z_max_abs_difference": gradient_z_max_abs_difference,
        "gradient_z_bitwise_equal": bool(np.array_equal(full_gz, checkpoint_gz)),
        "full_derivative_history_bytes": full_history_bytes,
        "checkpoint_state_bytes": checkpoint_state_bytes,
        "maximum_replay_block_bytes": replay_block_bytes,
        "checkpoint_peak_to_full_history_ratio": float(
            checkpoint_peak_bytes / max(full_history_bytes, 1)
        ),
    }


def topography_full_gradient_test(
    grid: Grid,
    model: Model,
    geometry: ImmersedTopography,
    seed: int = 20260717,
    checkpoint_interval: int = 0,
) -> dict[str, float | int]:
    """Finite-difference check of the complete shot objective and R gradient."""
    if grid.nt < 8:
        raise ValueError("full topography gradient test requires at least eight time steps")
    rng = np.random.default_rng(seed)
    first_active = np.argmax(geometry.active, axis=0)
    source_ix = grid.nx // 2
    source_iz = int(first_active[source_ix])
    fpeak = min(12.0, 0.08 / grid.dt)
    delay = min(0.04, 0.25 * (grid.nt - 1) * grid.dt)
    phase = np.pi * fpeak * (grid.t - delay)
    wavelet = (1.0 - 2.0 * phase * phase) * np.exp(-phase * phase)
    shot = Shot(iz=source_iz, ix=source_ix, wavelet=wavelet)
    margin = min(4, max(grid.nx // 8, 1))
    receiver_ix = np.unique(
        np.rint(
            np.linspace(margin, grid.nx - 1 - margin, min(9, grid.nx - 2 * margin))
        ).astype(np.int64)
    )
    receivers = np.column_stack(
        [first_active[receiver_ix], receiver_ix]
    ).astype(np.int64)

    active = geometry.active
    true_rx = np.zeros(active.shape, dtype=np.float64)
    true_rz = np.zeros_like(true_rx)
    current_rx = np.zeros_like(true_rx)
    current_rz = np.zeros_like(true_rx)
    true_rx[active] = 2.0e-4 * rng.normal(size=np.count_nonzero(active))
    true_rz[active] = 2.0e-4 * rng.normal(size=np.count_nonzero(active))
    current_rx[active] = 4.0e-5 * rng.normal(size=np.count_nonzero(active))
    current_rz[active] = 4.0e-5 * rng.normal(size=np.count_nonzero(active))
    direction_rx = np.zeros_like(true_rx)
    direction_rz = np.zeros_like(true_rz)
    direction_rx[active] = rng.normal(size=np.count_nonzero(active))
    direction_rz[active] = rng.normal(size=np.count_nonzero(active))
    direction_norm = np.sqrt(
        float(np.sum(direction_rx * direction_rx + direction_rz * direction_rz))
    )
    direction_rx /= direction_norm
    direction_rz /= direction_norm

    observed = forward_shot_topography_cpml(
        grid,
        model,
        true_rx,
        true_rz,
        shot,
        receivers,
        geometry,
    ).data

    def evaluate(
        rx: np.ndarray,
        rz: np.ndarray,
        *,
        gradient: bool,
    ):
        forward = forward_shot_topography_cpml(
            grid,
            model,
            rx,
            rz,
            shot,
            receivers,
            geometry,
            store_derivatives=gradient and checkpoint_interval <= 0,
            wavefield_dtype=np.float64,
            checkpoint_interval=(
                checkpoint_interval if gradient and checkpoint_interval > 0 else None
            ),
        )
        residual = observed - forward.data
        objective = 0.5 * grid.dt * float(np.sum(residual * residual))
        if not gradient:
            return objective
        grad_rx, grad_rz = gradient_shot_topography_cpml(
            grid,
            model,
            rx,
            rz,
            forward,
            receivers,
            residual,
            geometry,
        )
        return objective, grad_rx, grad_rz

    objective, grad_rx, grad_rz = evaluate(
        current_rx, current_rz, gradient=True
    )
    inner_product = float(
        np.sum(grad_rx * direction_rx + grad_rz * direction_rz)
    )
    best: tuple[float, float, float] | None = None
    for epsilon in (1.0e-4, 3.0e-5, 1.0e-5):
        plus = evaluate(
            current_rx + epsilon * direction_rx,
            current_rz + epsilon * direction_rz,
            gradient=False,
        )
        minus = evaluate(
            current_rx - epsilon * direction_rx,
            current_rz - epsilon * direction_rz,
            gradient=False,
        )
        finite_difference = float((plus - minus) / (2.0 * epsilon))
        relative_error = abs(finite_difference - inner_product) / max(
            abs(finite_difference), abs(inner_product), 1.0e-300
        )
        candidate = (relative_error, finite_difference, epsilon)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return {
        "objective": float(objective),
        "finite_difference": best[1],
        "inner_product": inner_product,
        "relative_error": best[0],
        "epsilon": best[2],
        "checkpoint_interval": int(checkpoint_interval),
    }


def topography_step_adjoint_test(
    grid: Grid,
    model: Model,
    geometry: ImmersedTopography,
    seed: int = 20240624,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    gx = 1.0e-3 * rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    gz = 1.0e-3 * rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    p_prev = rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    p_curr = rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    memory = {
        key: rng.normal(size=(grid.nz, grid.nx)) * geometry.active
        for key in _zero_memory(grid)
    }
    p_next, memory_new, _px, _pz = topography_forward_step(
        p_prev, p_curr, memory, grid, model, gx, gz, geometry
    )
    test_curr = rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    test_next = rng.normal(size=(grid.nz, grid.nx)) * geometry.active
    test_memory = {
        key: rng.normal(size=(grid.nz, grid.nx)) * geometry.active
        for key in memory_new
    }
    adj_prev, adj_curr, adj_memory, _adj_spatial = (
        topography_forward_step_transpose(
            test_curr,
            test_next,
            test_memory,
            grid,
            model,
            gx,
            gz,
            geometry,
        )
    )
    lhs = float(np.sum(p_curr * test_curr) + np.sum(p_next * test_next))
    rhs = float(np.sum(p_prev * adj_prev) + np.sum(p_curr * adj_curr))
    for key in memory:
        lhs += float(np.sum(memory_new[key] * test_memory[key]))
        rhs += float(np.sum(memory[key] * adj_memory[key]))
    return {
        "lhs": lhs,
        "rhs": rhs,
        "absolute_error": abs(lhs - rhs),
        "relative_error": abs(lhs - rhs)
        / max(abs(lhs), abs(rhs), 1.0e-300),
    }
