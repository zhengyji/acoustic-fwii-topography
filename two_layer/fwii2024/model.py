from __future__ import annotations

import numpy as np

from .fd import dz_second_order
from .types import Acquisition, CpmlCoefficients, Grid, Model, Shot


def index_from_position(value: float, spacing: float, n: int) -> int:
    return int(np.clip(round(value / spacing), 0, n - 1))


def ricker(t: np.ndarray, f0: float, t0: float) -> np.ndarray:
    x = np.pi * f0 * (t - t0)
    return (1.0 - 2.0 * x * x) * np.exp(-x * x)


def build_three_layer_field(
    grid: Grid,
    z1: float,
    z2: float,
    values: tuple[float, float, float],
) -> np.ndarray:
    if not (0.0 < z1 < z2 < grid.z[-1]):
        raise ValueError("Require 0 < z1 < z2 < model depth")
    top, mid, bot = np.asarray(values, dtype=np.float64)
    field = np.empty((grid.nz, grid.nx), dtype=np.float64)
    field[grid.z < z1, :] = top
    field[(grid.z >= z1) & (grid.z < z2), :] = mid
    field[grid.z >= z2, :] = bot
    return field


def pml_sigma_1d(
    n: int,
    spacing: float,
    npml: int,
    vmax: float,
    reflection: float = 1.0e-8,
    power: int = 3,
) -> np.ndarray:
    sigma = np.zeros(n, dtype=np.float64)
    if npml <= 0:
        return sigma
    if 2 * npml >= n:
        raise ValueError("npml must be smaller than half the grid size")
    thickness = npml * spacing
    sigma_max = -float(power + 1) * vmax * np.log(reflection) / (2.0 * thickness)
    for i in range(npml):
        rel = (npml - i) / npml
        value = sigma_max * rel**power
        sigma[i] = value
        sigma[n - 1 - i] = value
    return sigma


def _cpml_1d(
    n: int,
    spacing: float,
    npml: int,
    vmax: float,
    dt: float,
    reflection: float,
    power: int,
    kappa_max: float,
    alpha_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if npml <= 0:
        return (
            np.ones(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
        )
    if 2 * npml >= n:
        raise ValueError("npml must be smaller than half the grid size")
    if kappa_max < 1.0:
        raise ValueError("CPML kappa_max must be >= 1")

    sigma = pml_sigma_1d(n, spacing, npml, vmax, reflection, power)
    sigma_max = float(np.max(sigma))
    kappa = np.ones(n, dtype=np.float64)
    alpha = np.zeros(n, dtype=np.float64)
    if sigma_max > 0.0:
        for i in range(npml):
            rel = (npml - i) / npml
            shape = rel**power
            left = i
            right = n - 1 - i
            kappa_value = 1.0 + (kappa_max - 1.0) * shape
            alpha_value = alpha_max * (1.0 - rel)
            kappa[left] = kappa_value
            kappa[right] = kappa_value
            alpha[left] = alpha_value
            alpha[right] = alpha_value

    decay = sigma / kappa + alpha
    b = np.exp(-decay * dt)
    a = np.zeros(n, dtype=np.float64)
    denom = kappa * (sigma + kappa * alpha)
    active = denom > 0.0
    a[active] = sigma[active] * (b[active] - 1.0) / denom[active]
    return kappa, a, b


def build_cpml_coefficients(
    grid: Grid,
    npml: int,
    vmax: float,
    reflection: float = 1.0e-8,
    power: int = 3,
    kappa_max: float = 1.0,
    alpha_max: float = 0.0,
) -> CpmlCoefficients:
    kappa_x, a_x, b_x = _cpml_1d(
        grid.nx,
        grid.dx,
        npml,
        vmax,
        grid.dt,
        reflection,
        power,
        kappa_max,
        alpha_max,
    )
    kappa_z, a_z, b_z = _cpml_1d(
        grid.nz,
        grid.dz,
        npml,
        vmax,
        grid.dt,
        reflection,
        power,
        kappa_max,
        alpha_max,
    )
    return CpmlCoefficients(
        kappa_x=kappa_x[None, :],
        kappa_z=kappa_z[:, None],
        a_x=a_x[None, :],
        a_z=a_z[:, None],
        b_x=b_x[None, :],
        b_z=b_z[:, None],
        alpha_max=float(alpha_max),
        kappa_max=float(kappa_max),
    )


def physical_mask(grid: Grid, npml: int) -> np.ndarray:
    mask = np.ones((grid.nz, grid.nx), dtype=bool)
    if npml > 0:
        mask[:npml, :] = False
        mask[-npml:, :] = False
        mask[:, :npml] = False
        mask[:, -npml:] = False
    return mask


def build_model(
    grid: Grid,
    velocity: np.ndarray,
    npml: int,
    pml_reflection: float = 1.0e-8,
    pml_power: int = 3,
    boundary: str = "split",
    cpml_kappa_max: float = 1.0,
    cpml_alpha_max: float = 0.0,
) -> Model:
    if boundary not in {"split", "cpml"}:
        raise ValueError("boundary must be 'split' or 'cpml'")
    vmax = float(np.max(velocity))
    sigmax_1d = pml_sigma_1d(grid.nx, grid.dx, npml, vmax, pml_reflection, pml_power)
    sigmaz_1d = pml_sigma_1d(grid.nz, grid.dz, npml, vmax, pml_reflection, pml_power)
    sigmax = np.broadcast_to(sigmax_1d[None, :], (grid.nz, grid.nx)).copy()
    sigmaz = np.broadcast_to(sigmaz_1d[:, None], (grid.nz, grid.nx)).copy()
    zeros = np.zeros_like(velocity)
    cpml = None
    if boundary == "cpml":
        cpml = build_cpml_coefficients(
            grid,
            npml,
            vmax,
            reflection=pml_reflection,
            power=pml_power,
            kappa_max=cpml_kappa_max,
            alpha_max=cpml_alpha_max,
        )
    return Model(
        velocity=velocity,
        gx=zeros.copy(),
        gz=zeros.copy(),
        sigmax=sigmax,
        sigmaz=sigmaz,
        npml=npml,
        cpml=cpml,
    )


def build_reflectivity_from_layer_values(
    grid: Grid,
    z1: float,
    z2: float,
    values: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = build_three_layer_field(grid, z1, z2, values)
    mx = np.zeros_like(base)
    mz = dz_second_order(base, grid.dz)
    return base, mx, mz


def build_line_acquisition(
    grid: Grid,
    nshots: int,
    nreceivers: int,
    source_z: float,
    receiver_z: float,
    source_x_min: float,
    source_x_max: float,
    receiver_x_min: float,
    receiver_x_max: float,
    fpeak: float,
    source_delay: float,
    source_scale: float,
) -> Acquisition:
    wavelet = ricker(grid.t, fpeak, source_delay)
    wavelet /= max(float(np.max(np.abs(wavelet))), 1.0e-300)
    sx_positions = np.linspace(source_x_min, source_x_max, nshots)
    rx_positions = np.linspace(receiver_x_min, receiver_x_max, nreceivers)
    source_iz = index_from_position(source_z, grid.dz, grid.nz)
    receiver_iz = index_from_position(receiver_z, grid.dz, grid.nz)

    shots = [
        Shot(
            iz=source_iz,
            ix=index_from_position(float(x), grid.dx, grid.nx),
            wavelet=wavelet.copy(),
            scale=source_scale,
        )
        for x in sx_positions
    ]
    receivers = np.array(
        [(receiver_iz, index_from_position(float(x), grid.dx, grid.nx)) for x in rx_positions],
        dtype=np.int64,
    )
    return Acquisition(shots=shots, receivers=receivers)
