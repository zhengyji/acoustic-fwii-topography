"""Velocity-only reflectivity initialization; no wave propagation or true R."""
import json
from pathlib import Path

import numpy as np

from fwii2024.initial_reflectivity import gardner_density
from run_topography_lbfgs_stage4 import apply_coefficient_extension, compute_impedance_reflectivity
from topopml5.inversion_guard import sha


def velocity_reflectivity(grid, positive_vp, support, geometry=None):
    """Estimate rho BEFORE boundary extension, then use the production R stencil."""
    vp = np.asarray(positive_vp, dtype=np.float64)
    if support.shape != vp.shape or support.dtype != np.bool_:
        raise ValueError('Invalid initial-reflectivity support')
    rho = gardner_density(vp, coefficient=310., exponent=.25)
    if geometry is not None:
        vp = apply_coefficient_extension(geometry, vp)
        rho = apply_coefficient_extension(geometry, rho)
    _, rx, rz = compute_impedance_reflectivity(None, grid, vp, rho)
    for field in (rx, rz):
        field[~support] = 0.
        if not np.isfinite(field).all():
            raise ValueError('Nonfinite initial reflectivity')
    return rx, rz


def save_initial_reflectivity(folder, fields, sigma_grid, extension):
    folder = Path(folder)
    target = folder/'initial_reflectivity.npz'
    metadata_path = folder/'initial_reflectivity.json'
    if target.exists() or metadata_path.exists():
        raise FileExistsError('Refusing to replace initial reflectivity')
    rx, rz = fields
    np.savez_compressed(target, rx=rx, rz=rz, reflectivity_unit='m^-1',
                        processing='Velocity-derived prior; no true density or true reflectivity')
    metadata = dict(
        mode='gardner', sigma_grid=float(sigma_grid), smoothing_sigma_m=float(sigma_grid)*15.,
        density_relation='rho0 = 310 * Vp0**0.25; Vp0 in m/s, rho0 in kg/m^3',
        reflectivity_definition='Ri = Di(rho0*Vp0)/(2*rho0*Vp0)',
        derivative_order=4, coefficient_extension=extension,
        true_density_used=False, true_reflectivity_used=False,
        outside_physical_subsurface='zero',
        nonupdated_subsurface='retain initial reflectivity',
        shape_z_x=list(rx.shape), dtype='float64',
        source_velocity='static/inv_velocity.f64',
        source_velocity_sha256=sha(folder/'static/inv_velocity.f64'),
        file=target.name, sha256=sha(target),
        rx_min_max=[float(rx.min()), float(rx.max())],
        rz_min_max=[float(rz.min()), float(rz.max())],
    )
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')


def load_initial_reflectivity(folder, shape, config):
    """Legacy zero cases stay zero; a declared prior must exist and verify."""
    folder = Path(folder)
    mode = config.get('initial_reflectivity', 'zero')
    if mode == 'zero':
        return np.zeros(shape), np.zeros(shape)
    if mode != 'gardner':
        raise ValueError('Unsupported initial reflectivity: '+str(mode))
    metadata = json.loads((folder/'initial_reflectivity.json').read_text())
    path = folder/'initial_reflectivity.npz'
    if (metadata['mode'] != mode or metadata['file'] != path.name
            or metadata['sha256'] != sha(path)
            or metadata['source_velocity_sha256'] != sha(folder/'static/inv_velocity.f64')):
        raise ValueError('Initial reflectivity/velocity fingerprint mismatch')
    with np.load(path, allow_pickle=False) as data:
        fields = tuple(data[key] for key in ('rx', 'rz'))
    if any(a.shape != tuple(shape) or a.dtype != np.float64 or not np.isfinite(a).all()
           for a in fields):
        raise ValueError('Invalid initial reflectivity arrays')
    return fields
