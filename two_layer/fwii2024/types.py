from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    nx: int
    nz: int
    nt: int
    dx: float
    dz: float
    dt: float
    order: int = 4

    @property
    def x(self) -> np.ndarray:
        return np.arange(self.nx, dtype=np.float64) * self.dx

    @property
    def z(self) -> np.ndarray:
        return np.arange(self.nz, dtype=np.float64) * self.dz

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.nt, dtype=np.float64) * self.dt


@dataclass(frozen=True)
class Shot:
    iz: int
    ix: int
    wavelet: np.ndarray
    scale: float = 1.0


@dataclass(frozen=True)
class Acquisition:
    shots: list[Shot]
    receivers: np.ndarray


@dataclass(frozen=True)
class CpmlCoefficients:
    kappa_x: np.ndarray
    kappa_z: np.ndarray
    a_x: np.ndarray
    a_z: np.ndarray
    b_x: np.ndarray
    b_z: np.ndarray
    alpha_max: float
    kappa_max: float


@dataclass(frozen=True)
class Model:
    velocity: np.ndarray
    gx: np.ndarray
    gz: np.ndarray
    sigmax: np.ndarray
    sigmaz: np.ndarray
    npml: int
    cpml: CpmlCoefficients | None = None


@dataclass(frozen=True)
class ShotRecord:
    p: np.ndarray | None
    data: np.ndarray


@dataclass(frozen=True)
class AdjointRecord:
    lamx: np.ndarray
    lamz: np.ndarray


@dataclass(frozen=True)
class GradientResult:
    objective: float
    grad_mx: np.ndarray
    grad_mz: np.ndarray
    residual_norm: float
    data_norm: float
    scales: list[float]
