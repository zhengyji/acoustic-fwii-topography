from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate1d

from .types import Grid


D1_COEFFS: dict[int, np.ndarray] = {
    2: np.array([-1.0 / 2.0, 0.0, 1.0 / 2.0], dtype=np.float64),
    4: np.array([1.0 / 12.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, -1.0 / 12.0], dtype=np.float64),
    6: np.array(
        [-1.0 / 60.0, 3.0 / 20.0, -3.0 / 4.0, 0.0,
         3.0 / 4.0, -3.0 / 20.0, 1.0 / 60.0],
        dtype=np.float64,
    ),
    8: np.array(
        [1.0 / 280.0, -4.0 / 105.0, 1.0 / 5.0, -4.0 / 5.0, 0.0,
         4.0 / 5.0, -1.0 / 5.0, 4.0 / 105.0, -1.0 / 280.0],
        dtype=np.float64,
    ),
}

D2_COEFFS: dict[int, np.ndarray] = {
    2: np.array([1.0, -2.0, 1.0], dtype=np.float64),
    4: np.array([-1.0 / 12.0, 4.0 / 3.0, -5.0 / 2.0, 4.0 / 3.0, -1.0 / 12.0], dtype=np.float64),
    6: np.array(
        [1.0 / 90.0, -3.0 / 20.0, 3.0 / 2.0, -49.0 / 18.0,
         3.0 / 2.0, -3.0 / 20.0, 1.0 / 90.0],
        dtype=np.float64,
    ),
    8: np.array(
        [-1.0 / 560.0, 8.0 / 315.0, -1.0 / 5.0, 8.0 / 5.0,
         -205.0 / 72.0, 8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0,
         -1.0 / 560.0],
        dtype=np.float64,
    ),
}

SECOND_ORDER_D1 = D1_COEFFS[2]


def d1(a: np.ndarray, axis: int, spacing: float, order: int, mode: str = "constant") -> np.ndarray:
    cval = 0.0 if mode == "constant" else 0.0
    return correlate1d(a, D1_COEFFS[order], axis=axis, mode=mode, cval=cval) / spacing


def d2(a: np.ndarray, axis: int, spacing: float, order: int, mode: str = "constant") -> np.ndarray:
    cval = 0.0 if mode == "constant" else 0.0
    return correlate1d(a, D2_COEFFS[order], axis=axis, mode=mode, cval=cval) / (spacing * spacing)


def dx(a: np.ndarray, grid: Grid) -> np.ndarray:
    return d1(a, axis=-1, spacing=grid.dx, order=grid.order)


def dz(a: np.ndarray, grid: Grid) -> np.ndarray:
    return d1(a, axis=-2, spacing=grid.dz, order=grid.order)


def dxx(a: np.ndarray, grid: Grid) -> np.ndarray:
    return d2(a, axis=-1, spacing=grid.dx, order=grid.order)


def dzz(a: np.ndarray, grid: Grid) -> np.ndarray:
    return d2(a, axis=-2, spacing=grid.dz, order=grid.order)


def dz_second_order(a: np.ndarray, spacing: float) -> np.ndarray:
    return correlate1d(a, SECOND_ORDER_D1, axis=0, mode="nearest") / spacing
