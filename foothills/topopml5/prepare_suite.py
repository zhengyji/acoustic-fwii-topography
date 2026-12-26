"""Build the free-surface experiment."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topopml5.run_preview import prepare_canadian, require_hpc, export_hybrid_case
from topopml5.acquisition import CASES, acquisition_spec, build_acquisition, receiver_coordinates, source_spec, FREQUENCIES_HZ
from topopml5.initial_model import velocity_reflectivity, save_initial_reflectivity
from run_topography_lbfgs_stage4 import (
    Grid, load_canadian_foothills_physical_model,
    build_sampled_piecewise_linear_immersed_topography, build_absorbing_top_geometry,
    apply_coefficient_extension, compute_impedance_reflectivity,
    build_topographic_absorbing_model, smooth_initial_vp,
)


def control(folder, boundary, fpeak=10., derivative_dtype=np.float32, profile='five_short',
            source_gridpoint=2,snapshots=True,receiver_gridpoint=2,inversion_sigma_grid=0.,
            initial_reflectivity='zero'):
    if initial_reflectivity not in ('zero', 'gardner'):
        raise ValueError('Unknown initial reflectivity')
    cfg = json.loads((ROOT/'configs/medium.json').read_text())
    spec=acquisition_spec(profile)
    source_parameters=source_spec(fpeak)
    cfg.update(upper_boundary=boundary, nshots=spec['nshots'], nreceivers=1668,
               max_abs_offset=spec['max_abs_offset_m'], mode='forward_modeling',
               fpeak=source_parameters['fpeak_hz'],source_delay=source_parameters['source_delay_s'],
               cpml_alpha_max=source_parameters['cpml_alpha_max_per_s'])
    args = SimpleNamespace(**cfg)
    physical = Grid(nx=1668, nz=667, nt=12001, dx=15., dz=15., dt=.0005, order=4)
    grid = Grid(nx=1788, nz=727, nt=12001, dx=15., dz=15., dt=.0005, order=4)
    v, rho, h, _ = load_canadian_foothills_physical_model(args, physical)
    if inversion_sigma_grid < 0 or not np.isfinite(inversion_sigma_grid):
        raise ValueError('Invalid background smoothing sigma')
    args.initial_vp_smoothing_sigma_grid = float(inversion_sigma_grid)
    if inversion_sigma_grid:
        args.initial_vp_smoothing_truncate = 4.
    initial_v = smooth_initial_vp(args, v) if inversion_sigma_grid else None
    x = (np.arange(grid.nx)-60)*15.
    terrain, _ = build_sampled_piecewise_linear_immersed_topography(args, grid, x, h, 60, 60)
    geometry = (build_absorbing_top_geometry(grid, x, terrain.surface_depth)
                if boundary == 'absorbing' else terrain)
    v = apply_coefficient_extension(geometry, np.pad(v, ((0,60),(60,60)), mode='edge'))
    rho = apply_coefficient_extension(geometry, np.pad(rho, ((0,60),(60,60)), mode='edge'))
    cfl=float(np.max(v[geometry.active])*.0005*np.sqrt(2.)/15.)
    if cfl>args.ibm_cfl_limit+1e-12:
        raise ValueError(f'Paper CFL limit exceeded: {cfl}')
    _, rx, rz = compute_impedance_reflectivity(args, grid, v, rho)
    support = np.zeros_like(geometry.active)
    support[:667,60:1728] = terrain.active[:667,60:1728]
    rx[~support] = 0.; rz[~support] = 0.
    initial_fields = None
    if initial_reflectivity == 'gardner':
        if initial_v is None:
            raise ValueError('Gardner suite requires a smoothed background')
        initial_fields = velocity_reflectivity(
            grid, np.pad(initial_v, ((0,60),(60,60)), mode='edge'), support, geometry)
    model = build_topographic_absorbing_model(args, grid, v, 30)
    inversion_model = model
    if initial_v is not None:
        initial_v = apply_coefficient_extension(
            geometry, np.pad(initial_v, ((0,60),(60,60)), mode='edge'))
        inversion_model = build_topographic_absorbing_model(args, grid, initial_v, 30)
        # As in the terrain-PML case, smoothing must not retune the absorbing layer.
        inversion_model = replace(inversion_model, cpml=model.cpml,
                                  sigmax=model.sigmax, sigmaz=model.sigmaz)
    first=np.argmax(terrain.active[:667,60:1728],axis=0)
    shots,receiver_lists,acquisition=build_acquisition(grid,first,fpeak=fpeak,profile=profile,
                                                     source_gridpoint=source_gridpoint,
                                                     receiver_gridpoint=receiver_gridpoint)
    if any(not geometry.active[s.iz,s.ix] for s in shots):
        raise ValueError('A source is outside the active medium')
    if any(not geometry.active[rec[:,0],rec[:,1]].all() for rec in receiver_lists):
        raise ValueError('A receiver is outside the active medium')
    snapshot_shot=(len(shots)+1)//2
    source = ROOT/'data/canadian_foothills_15m/canadian_foothills_15m_fields.npz'
    info = dict(boundary='horizontal CPML z=0..180 m' if boundary=='absorbing' else 'Caunt IBM free surface',
                scope='forward-only; no inversion', grid_nz_nx=[grid.nz,grid.nx],
                physical_grid_nz_nx=[667,1668], dx_m=15., dz_m=15., dt_s=.0005, nt=12001,
                time_s=6., **acquisition,
                source_z_m=[float(grid.z[s.iz]) for s in shots],
                **source_parameters, source_receiver_subsurface_gridpoint=(
                    source_gridpoint if source_gridpoint==receiver_gridpoint
                    and profile!='middle_horizontal' else None),
                source_subsurface_gridpoint=source_gridpoint,
                receiver_subsurface_gridpoint=receiver_gridpoint,
                inversion_vp_smoothing_sigma_grid=float(inversion_sigma_grid),
                model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                wavefield_snapshots=dict(shot=snapshot_shot,every_steps=2000,times_s=[1.,2.,3.,4.,5.,6.],
                    dtype='float32',layout='z,x',time_level='before advance; same as receivers'),
                coefficient_note='Original paper boundary-specific coefficient extension before differentiation.')
    if folder.exists():
        raise FileExistsError(folder)
    if not snapshots:
        info['wavefield_snapshots']=dict(enabled=False)
    export_hybrid_case(folder, grid=grid, geometry=geometry, true_model=model,
                      inversion_model=inversion_model, true_rx=rx, true_rz=rz, shots=shots,
                      receiver_lists=receiver_lists, checkpoint_interval=192,
                      wavefield_dtype=derivative_dtype, source_description=info)
    if initial_fields is not None:
        save_initial_reflectivity(folder, initial_fields, inversion_sigma_grid,
                                  'Boundary-specific IBM coefficient extension before differentiation')
    (folder/'legacy_boundary.txt').write_text(boundary+'\n')
    if snapshots:
        (folder/'snapshot_config.txt').write_text(f'{snapshot_shot} 2000\n')
    (folder/'preview_metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    np.savez_compressed(folder/'geometry.npz',x=x,z=grid.z,surface=terrain.surface_depth,
                        **receiver_coordinates(x, grid.z, receiver_lists),
                        source_x=info['source_x_m'],source_z=info['source_z_m'],
                        sigma=np.zeros_like(v,dtype=np.float32),vp=v.astype(np.float32))
    return info
