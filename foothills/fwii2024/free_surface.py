from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate1d

from .fd import D1_COEFFS, D2_COEFFS
from .model import build_cpml_coefficients, build_model
from .types import CpmlCoefficients, Grid, Model, Shot


Memory = dict[str, np.ndarray]


@dataclass(frozen=True)
class ForwardCheckpoint:
    """Exact float64 forward state at the start of one time step."""

    time_index: int
    p_prev: np.ndarray
    p_curr: np.ndarray
    memory: Memory


@dataclass(frozen=True)
class FreeSurfaceRecord:
    data: np.ndarray
    px: np.ndarray | None
    pz: np.ndarray | None
    checkpoints: tuple[ForwardCheckpoint, ...] | None = None
    checkpoint_interval: int | None = None
    derivative_dtype: str | None = None
    shot: Shot | None = None


def free_surface_active_mask(grid: Grid, surface_iz: int) -> np.ndarray:
    mask = np.zeros((grid.nz, grid.nx), dtype=bool)
    mask[surface_iz + 1 :, :] = True
    return mask


def free_surface_physical_mask(
    grid: Grid,
    npml: int,
    surface_iz: int,
    physical_nz: int,
) -> np.ndarray:
    mask = np.zeros((grid.nz, grid.nx), dtype=bool)
    z_stop = surface_iz + physical_nz
    x_stop = grid.nx - npml if npml > 0 else grid.nx
    mask[surface_iz + 1 : z_stop, npml:x_stop] = True
    return mask


def build_three_sided_cpml_model(
    grid: Grid,
    velocity: np.ndarray,
    npml: int,
    surface_iz: int,
    pml_reflection: float = 1.0e-8,
    pml_power: int = 3,
    cpml_kappa_max: float = 1.0,
    cpml_alpha_max: float = 0.0,
) -> Model:
    model = build_model(
        grid,
        velocity,
        npml=npml,
        pml_reflection=pml_reflection,
        pml_power=pml_power,
        boundary="cpml",
        cpml_kappa_max=cpml_kappa_max,
        cpml_alpha_max=cpml_alpha_max,
    )
    if model.cpml is None:
        raise RuntimeError("CPML construction failed")

    kappa_z = model.cpml.kappa_z.copy()
    a_z = model.cpml.a_z.copy()
    b_z = model.cpml.b_z.copy()
    kappa_z[: surface_iz + 1, :] = 1.0
    a_z[: surface_iz + 1, :] = 0.0
    b_z[: surface_iz + 1, :] = 1.0
    cpml = CpmlCoefficients(
        kappa_x=model.cpml.kappa_x.copy(),
        kappa_z=kappa_z,
        a_x=model.cpml.a_x.copy(),
        a_z=a_z,
        b_x=model.cpml.b_x.copy(),
        b_z=b_z,
        alpha_max=model.cpml.alpha_max,
        kappa_max=model.cpml.kappa_max,
    )
    sigmaz = model.sigmaz.copy()
    sigmaz[: surface_iz + 1, :] = 0.0
    velocity_x = correlate1d(
        velocity,
        D1_COEFFS[grid.order],
        axis=-1,
        mode="nearest",
    ) / grid.dx
    velocity_z = correlate1d(
        velocity,
        D1_COEFFS[grid.order],
        axis=-2,
        mode="nearest",
    ) / grid.dz
    gx = np.divide(
        velocity_x,
        velocity,
        out=np.zeros_like(velocity_x),
        where=velocity > 0.0,
    )
    gz = np.divide(
        velocity_z,
        velocity,
        out=np.zeros_like(velocity_z),
        where=velocity > 0.0,
    )
    return Model(
        velocity=model.velocity,
        gx=gx,
        gz=gz,
        sigmax=model.sigmax,
        sigmaz=sigmaz,
        npml=model.npml,
        cpml=cpml,
    )


def build_three_sided_sponge_model(
    grid: Grid,
    velocity: np.ndarray,
    npml: int,
    surface_iz: int,
    pml_reflection: float = 1.0e-8,
    pml_power: int = 3,
) -> Model:
    """Build a stable three-sided damping layer without CPML memories."""
    model = build_model(
        grid,
        velocity,
        npml=npml,
        pml_reflection=pml_reflection,
        pml_power=pml_power,
        boundary="split",
    )
    sigmaz = model.sigmaz.copy()
    sigmaz[: surface_iz + 1, :] = 0.0
    velocity_x = correlate1d(
        velocity,
        D1_COEFFS[grid.order],
        axis=-1,
        mode="nearest",
    ) / grid.dx
    velocity_z = correlate1d(
        velocity,
        D1_COEFFS[grid.order],
        axis=-2,
        mode="nearest",
    ) / grid.dz
    gx = np.divide(
        velocity_x,
        velocity,
        out=np.zeros_like(velocity_x),
        where=velocity > 0.0,
    )
    gz = np.divide(
        velocity_z,
        velocity,
        out=np.zeros_like(velocity_z),
        where=velocity > 0.0,
    )
    return Model(
        velocity=model.velocity,
        gx=gx,
        gz=gz,
        sigmax=model.sigmax,
        sigmaz=sigmaz,
        npml=model.npml,
        cpml=None,
    )


def build_four_sided_cpml_model(
    grid: Grid,
    velocity: np.ndarray,
    npml: int,
    top_depth_m: float,
    pml_reflection: float = 1.0e-10,
    pml_power: int = 3,
    cpml_kappa_max: float = 1.0,
    cpml_alpha_max: float = 0.0,
) -> Model:
    """Build a four-sided CPML with an independently sized top layer.

    The left, right, and bottom layers retain ``npml`` cells. The top CPML
    occupies ``0 <= z < top_depth_m``. This is used for the no-free-surface
    control: material properties are continued above the terrain, sources and
    receivers remain terrain-following, and upward energy exits through the
    horizontal top CPML instead of reflecting from a pressure-release surface.
    """
    top_cells = int(round(float(top_depth_m) / grid.dz))
    if top_cells < 2 or abs(top_cells * grid.dz - float(top_depth_m)) > 1.0e-9:
        raise ValueError(
            "top_depth_m must be a positive on-grid CPML interface of at least two cells"
        )
    if top_cells + npml + 2 >= grid.nz:
        raise ValueError("top and bottom CPML layers overlap")
    base = build_model(
        grid,
        velocity,
        npml=npml,
        pml_reflection=pml_reflection,
        pml_power=pml_power,
        boundary="cpml",
        cpml_kappa_max=cpml_kappa_max,
        cpml_alpha_max=cpml_alpha_max,
    )
    if base.cpml is None:
        raise RuntimeError("CPML construction failed")
    top = build_cpml_coefficients(
        grid,
        npml=top_cells,
        vmax=float(np.max(velocity)),
        reflection=pml_reflection,
        power=pml_power,
        kappa_max=cpml_kappa_max,
        alpha_max=cpml_alpha_max,
    )

    # Remove the default npml-cell top strip, then install the requested
    # top strip. Horizontal side CPML coefficients are unchanged.
    kappa_z = base.cpml.kappa_z.copy()
    a_z = base.cpml.a_z.copy()
    b_z = base.cpml.b_z.copy()
    kappa_z[:npml, :] = 1.0
    a_z[:npml, :] = 0.0
    b_z[:npml, :] = 1.0
    kappa_z[:top_cells, :] = top.kappa_z[:top_cells, :]
    a_z[:top_cells, :] = top.a_z[:top_cells, :]
    b_z[:top_cells, :] = top.b_z[:top_cells, :]
    cpml = CpmlCoefficients(
        kappa_x=base.cpml.kappa_x.copy(),
        kappa_z=kappa_z,
        a_x=base.cpml.a_x.copy(),
        a_z=a_z,
        b_x=base.cpml.b_x.copy(),
        b_z=b_z,
        alpha_max=base.cpml.alpha_max,
        kappa_max=base.cpml.kappa_max,
    )

    velocity_x = correlate1d(
        velocity, D1_COEFFS[grid.order], axis=-1, mode="nearest"
    ) / grid.dx
    velocity_z = correlate1d(
        velocity, D1_COEFFS[grid.order], axis=-2, mode="nearest"
    ) / grid.dz
    gx = np.divide(
        velocity_x,
        velocity,
        out=np.zeros_like(velocity_x),
        where=velocity > 0.0,
    )
    gz = np.divide(
        velocity_z,
        velocity,
        out=np.zeros_like(velocity_z),
        where=velocity > 0.0,
    )
    return Model(
        velocity=base.velocity,
        gx=gx,
        gz=gz,
        sigmax=np.zeros_like(base.sigmax),
        sigmaz=np.zeros_like(base.sigmaz),
        npml=npml,
        cpml=cpml,
    )


def _zero_memory(grid: Grid) -> Memory:
    return {
        "px": np.zeros((grid.nz, grid.nx), dtype=np.float64),
        "pxx": np.zeros((grid.nz, grid.nx), dtype=np.float64),
        "pz": np.zeros((grid.nz, grid.nx), dtype=np.float64),
        "pzz": np.zeros((grid.nz, grid.nx), dtype=np.float64),
    }


def _odd_extend(
    field: np.ndarray,
    surface_iz: int,
    radius: int,
) -> np.ndarray:
    out = field.copy()
    out[: surface_iz + 1, :] = 0.0
    for k in range(1, radius + 1):
        if surface_iz - k < 0 or surface_iz + k >= field.shape[0]:
            break
        out[surface_iz - k, :] = -field[surface_iz + k, :]
    return out


def _odd_extend_transpose(
    adj_extended: np.ndarray,
    surface_iz: int,
    radius: int,
    active: np.ndarray,
) -> np.ndarray:
    out = np.zeros_like(adj_extended)
    out[active] = adj_extended[active]
    for k in range(1, radius + 1):
        if surface_iz - k < 0 or surface_iz + k >= adj_extended.shape[0]:
            break
        out[surface_iz + k, :] -= adj_extended[surface_iz - k, :]
    out[~active] = 0.0
    return out


def _d1(
    field: np.ndarray,
    axis: int,
    spacing: float,
    order: int,
) -> np.ndarray:
    return correlate1d(
        field,
        D1_COEFFS[order],
        axis=axis,
        mode="constant",
        cval=0.0,
    ) / spacing


def _d1_transpose(
    field: np.ndarray,
    axis: int,
    spacing: float,
    order: int,
) -> np.ndarray:
    return correlate1d(
        field,
        D1_COEFFS[order][::-1],
        axis=axis,
        mode="constant",
        cval=0.0,
    ) / spacing


def _d2(
    field: np.ndarray,
    axis: int,
    spacing: float,
    order: int,
) -> np.ndarray:
    return correlate1d(
        field,
        D2_COEFFS[order],
        axis=axis,
        mode="constant",
        cval=0.0,
    ) / (spacing * spacing)


def _cpml_axis(
    model: Model,
    axis: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if model.cpml is None:
        raise ValueError("CPML coefficients are required")
    if axis == -1:
        active = (np.abs(model.cpml.a_x) > 0.0) | (
            np.abs(model.cpml.kappa_x - 1.0) > 0.0
        )
        return (
            model.cpml.kappa_x,
            model.cpml.a_x,
            model.cpml.b_x,
            active,
            0.0,
        )
    if axis == -2:
        active = (np.abs(model.cpml.a_z) > 0.0) | (
            np.abs(model.cpml.kappa_z - 1.0) > 0.0
        )
        return (
            model.cpml.kappa_z,
            model.cpml.a_z,
            model.cpml.b_z,
            active,
            0.0,
        )
    raise ValueError("axis must be -1 or -2")


def _cpml_d1_forward(
    field: np.ndarray,
    memory: np.ndarray,
    grid: Grid,
    model: Model,
    axis: int,
    active_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    spacing = grid.dx if axis == -1 else grid.dz
    kappa, acoef, bcoef, _cpml_active, _ = _cpml_axis(model, axis)
    raw = _d1(field, axis, spacing, grid.order)
    memory_new = (bcoef * memory + acoef * raw) * active_state
    stretched = raw / kappa + memory_new
    return stretched, memory_new


def _cpml_d1_transpose(
    adj_stretched: np.ndarray,
    adj_memory_new: np.ndarray,
    grid: Grid,
    model: Model,
    axis: int,
    active_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    spacing = grid.dx if axis == -1 else grid.dz
    kappa, acoef, bcoef, _cpml_active, _ = _cpml_axis(model, axis)
    adj_memory_total = active_state * (adj_stretched + adj_memory_new)
    adj_raw = adj_stretched / kappa + acoef * adj_memory_total
    adj_memory_old = bcoef * adj_memory_total
    adj_field = _d1_transpose(adj_raw, axis, spacing, grid.order)
    return adj_field, adj_memory_old


def _cpml_d2_forward(
    field: np.ndarray,
    memory_1: np.ndarray,
    memory_2: np.ndarray,
    grid: Grid,
    model: Model,
    axis: int,
    active_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spacing = grid.dx if axis == -1 else grid.dz
    kappa, acoef, bcoef, cpml_active, _ = _cpml_axis(model, axis)
    if np.any(np.abs(kappa - 1.0) > 0.0):
        raise ValueError("direct-D2 CPML requires cpml_kappa_max=1.0")
    memory_active = active_state & np.broadcast_to(cpml_active, field.shape)

    raw_first = _d1(field, axis, spacing, grid.order)
    memory_1_new = memory_active * (
        bcoef * memory_1 + acoef * raw_first
    )
    first = raw_first + memory_1_new

    second_driver = _d2(field, axis, spacing, grid.order) + _d1(
        memory_1_new, axis, spacing, grid.order
    )
    memory_2_new = memory_active * (
        bcoef * memory_2 + acoef * second_driver
    )
    second = second_driver + memory_2_new
    return second, first, memory_1_new, memory_2_new


def _cpml_d2_transpose(
    adj_out: np.ndarray,
    adj_first_direct: np.ndarray,
    adj_memory_1_new: np.ndarray,
    adj_memory_2_new: np.ndarray,
    grid: Grid,
    model: Model,
    axis: int,
    active_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spacing = grid.dx if axis == -1 else grid.dz
    kappa, acoef, bcoef, cpml_active, _ = _cpml_axis(model, axis)
    if np.any(np.abs(kappa - 1.0) > 0.0):
        raise ValueError("direct-D2 CPML requires cpml_kappa_max=1.0")
    memory_active = active_state & np.broadcast_to(
        cpml_active, adj_out.shape
    )

    adj_memory_2_total = memory_active * (
        adj_out + adj_memory_2_new
    )
    adj_second_driver = adj_out + acoef * adj_memory_2_total
    adj_memory_2_old = bcoef * adj_memory_2_total

    adj_field = _d2(
        adj_second_driver, axis, spacing, grid.order
    )
    adj_memory_1_total = _d1_transpose(
        adj_second_driver, axis, spacing, grid.order
    )
    adj_field += _d1_transpose(
        adj_first_direct, axis, spacing, grid.order
    )
    adj_memory_1_total += adj_first_direct + adj_memory_1_new
    adj_memory_1_total *= memory_active
    adj_memory_1_old = bcoef * adj_memory_1_total
    adj_field += _d1_transpose(
        acoef * adj_memory_1_total, axis, spacing, grid.order
    )
    return adj_field, adj_memory_1_old, adj_memory_2_old


def free_surface_spatial_forward(
    p: np.ndarray,
    memory: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    surface_iz: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Memory]:
    active = free_surface_active_mask(grid, surface_iz)
    radius = len(D1_COEFFS[grid.order]) // 2
    extended = _odd_extend(p, surface_iz, radius)
    pxx, px, mem_px, mem_pxx = _cpml_d2_forward(
        extended, memory["px"], memory["pxx"], grid, model, -1, active
    )
    pzz, pz, mem_pz, mem_pzz = _cpml_d2_forward(
        extended, memory["pz"], memory["pzz"], grid, model, -2, active
    )
    spatial = (pxx + pzz + gx * px + gz * pz) * active
    memory_new = {
        "px": mem_px,
        "pxx": mem_pxx,
        "pz": mem_pz,
        "pzz": mem_pzz,
    }
    return spatial, px, pz, memory_new


def free_surface_spatial_transpose(
    adj_spatial: np.ndarray,
    adj_memory_new: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    surface_iz: int,
) -> tuple[np.ndarray, Memory]:
    active = free_surface_active_mask(grid, surface_iz)
    adj_spatial = adj_spatial * active
    adj_x, adj_mem_px, adj_mem_pxx = _cpml_d2_transpose(
        adj_spatial,
        gx * adj_spatial,
        adj_memory_new["px"],
        adj_memory_new["pxx"],
        grid,
        model,
        -1,
        active,
    )
    adj_z, adj_mem_pz, adj_mem_pzz = _cpml_d2_transpose(
        adj_spatial,
        gz * adj_spatial,
        adj_memory_new["pz"],
        adj_memory_new["pzz"],
        grid,
        model,
        -2,
        active,
    )
    radius = len(D1_COEFFS[grid.order]) // 2
    adj_p = _odd_extend_transpose(
        adj_x + adj_z, surface_iz, radius, active
    )
    adj_memory_old = {
        "px": adj_mem_px,
        "pxx": adj_mem_pxx,
        "pz": adj_mem_pz,
        "pzz": adj_mem_pzz,
    }
    return adj_p, adj_memory_old


def free_surface_forward_step(
    p_prev: np.ndarray,
    p_curr: np.ndarray,
    memory: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    surface_iz: int,
    source: np.ndarray | None = None,
) -> tuple[np.ndarray, Memory, np.ndarray, np.ndarray]:
    active = free_surface_active_mask(grid, surface_iz)
    spatial, px, pz, memory_new = free_surface_spatial_forward(
        p_curr, memory, grid, model, gx, gz, surface_iz
    )
    rhs = model.velocity * model.velocity * spatial
    if source is not None:
        rhs = rhs + source
    p_next = active * (
        2.0 * p_curr - p_prev + grid.dt * grid.dt * rhs
    )
    return p_next, memory_new, px, pz


def free_surface_forward_step_transpose(
    adj_output_curr: np.ndarray,
    adj_output_next: np.ndarray,
    adj_memory_new: Memory,
    grid: Grid,
    model: Model,
    gx: np.ndarray,
    gz: np.ndarray,
    surface_iz: int,
) -> tuple[np.ndarray, np.ndarray, Memory, np.ndarray]:
    active = free_surface_active_mask(grid, surface_iz)
    q = adj_output_next * active
    adj_spatial = (
        grid.dt * grid.dt * model.velocity * model.velocity * q
    )
    adj_from_spatial, adj_memory_old = free_surface_spatial_transpose(
        adj_spatial,
        adj_memory_new,
        grid,
        model,
        gx,
        gz,
        surface_iz,
    )
    adj_p_prev = -q
    adj_p_curr = active * (adj_output_curr + 2.0 * q) + adj_from_spatial
    return adj_p_prev, adj_p_curr, adj_memory_old, adj_spatial


def forward_shot_free_surface_cpml(
    grid: Grid,
    model: Model,
    mx: np.ndarray,
    mz: np.ndarray,
    shot: Shot,
    receivers: np.ndarray,
    surface_iz: int,
    store_derivatives: bool = False,
    wavefield_dtype: np.dtype | type = np.float32,
) -> FreeSurfaceRecord:
    active = free_surface_active_mask(grid, surface_iz)
    if not active[shot.iz, shot.ix]:
        raise ValueError("source must be below the free surface")
    if np.any(~active[receivers[:, 0], receivers[:, 1]]):
        raise ValueError("receivers must be below the free surface")

    gx = model.gx + mx
    gz = model.gz + mz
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

    for it in range(grid.nt):
        data[it] = p_curr[receivers[:, 0], receivers[:, 1]]
        source = np.zeros_like(p_curr)
        source[shot.iz, shot.ix] = (
            model.velocity[shot.iz, shot.ix] ** 2
            * shot.scale
            * shot.wavelet[it]
        )
        p_next, memory, px, pz = free_surface_forward_step(
            p_prev,
            p_curr,
            memory,
            grid,
            model,
            gx,
            gz,
            surface_iz,
            source=source,
        )
        if store_derivatives:
            px_store[it] = px
            pz_store[it] = pz
        p_prev, p_curr = p_curr, p_next

    return FreeSurfaceRecord(data=data, px=px_store, pz=pz_store)


def gradient_shot_free_surface_cpml(
    grid: Grid,
    model: Model,
    mx: np.ndarray,
    mz: np.ndarray,
    forward: FreeSurfaceRecord,
    receivers: np.ndarray,
    residual: np.ndarray,
    surface_iz: int,
) -> tuple[np.ndarray, np.ndarray]:
    if forward.px is None or forward.pz is None:
        raise ValueError("forward stretched derivatives must be stored")

    gx = model.gx + mx
    gz = model.gz + mz
    active = free_surface_active_mask(grid, surface_iz)
    adj_memory = _zero_memory(grid)
    adj_output_curr = np.zeros((grid.nz, grid.nx), dtype=np.float64)
    adj_output_next = np.zeros_like(adj_output_curr)
    grad_mx = np.zeros_like(adj_output_curr)
    grad_mz = np.zeros_like(adj_output_curr)

    def inject(it: int) -> np.ndarray:
        out = np.zeros_like(adj_output_curr)
        values = -grid.dt * residual[it]
        np.add.at(
            out,
            (receivers[:, 0], receivers[:, 1]),
            values,
        )
        return out

    adj_output_curr += inject(grid.nt - 1)
    for it in range(grid.nt - 1, -1, -1):
        adj_p_prev, adj_p_curr, adj_memory, adj_spatial = (
            free_surface_forward_step_transpose(
                adj_output_curr,
                adj_output_next,
                adj_memory,
                grid,
                model,
                gx,
                gz,
                surface_iz,
            )
        )
        grad_mx += adj_spatial * np.asarray(forward.px[it], dtype=np.float64)
        grad_mz += adj_spatial * np.asarray(forward.pz[it], dtype=np.float64)
        if it > 0:
            adj_output_curr = adj_p_prev + inject(it - 1)
            adj_output_next = adj_p_curr

    grad_mx[~active] = 0.0
    grad_mz[~active] = 0.0
    return grad_mx, grad_mz


def free_surface_step_adjoint_test(
    grid: Grid,
    model: Model,
    surface_iz: int,
    seed: int = 20240622,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    active = free_surface_active_mask(grid, surface_iz)
    gx = 1.0e-3 * rng.normal(size=(grid.nz, grid.nx)) * active
    gz = 1.0e-3 * rng.normal(size=(grid.nz, grid.nx)) * active
    p_prev = rng.normal(size=(grid.nz, grid.nx)) * active
    p_curr = rng.normal(size=(grid.nz, grid.nx)) * active
    memory = {
        key: rng.normal(size=(grid.nz, grid.nx)) * active
        for key in _zero_memory(grid)
    }

    p_next, memory_new, _px, _pz = free_surface_forward_step(
        p_prev,
        p_curr,
        memory,
        grid,
        model,
        gx,
        gz,
        surface_iz,
    )
    test_curr = rng.normal(size=(grid.nz, grid.nx)) * active
    test_next = rng.normal(size=(grid.nz, grid.nx)) * active
    test_memory = {
        key: rng.normal(size=(grid.nz, grid.nx)) * active
        for key in memory_new
    }
    adj_prev, adj_curr, adj_memory, _adj_spatial = (
        free_surface_forward_step_transpose(
            test_curr,
            test_next,
            test_memory,
            grid,
            model,
            gx,
            gz,
            surface_iz,
        )
    )

    lhs = float(np.sum(p_curr * test_curr) + np.sum(p_next * test_next))
    rhs = float(np.sum(p_prev * adj_prev) + np.sum(p_curr * adj_curr))
    for key in memory:
        lhs += float(np.sum(memory_new[key] * test_memory[key]))
        rhs += float(np.sum(memory[key] * adj_memory[key]))
    relative_error = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0e-300)
    return {
        "lhs": lhs,
        "rhs": rhs,
        "absolute_error": abs(lhs - rhs),
        "relative_error": relative_error,
    }
