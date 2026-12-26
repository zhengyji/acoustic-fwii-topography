"""Construct and export the surface-following absorbing boundary."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

PKG=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PKG))
from fwii2024.types import Grid, Shot
from fwii2024.model import ricker, build_model
from fwii2024.hybrid_stage4 import export_hybrid_case
from run_topography_lbfgs_stage4 import build_absorbing_top_geometry, compute_impedance_reflectivity
from topopml5.geometry import normal_geometry
from topopml5.acquisition import build_acquisition, receiver_coordinates, shot_receiver_coordinates, source_spec, FREQUENCIES_HZ
from scipy.ndimage import gaussian_filter, correlate1d
from fwii2024.fd import D1_COEFFS


def require_hpc():
    if not (PKG/'build/canadian5_normal_cpml').is_file():
        raise FileNotFoundError("Run make first to build the numerical backend.")


def export_case(folder,grid,x,z,surface,vp,rx,rz,shots,receivers,thickness,
                npml=30,normal=True,top_depth=None,extra=None,tangent_ratio=0.,
                derivative_dtype=np.float32,checkpoint_interval=192,inversion_vp=None,
                velocity_gradient_terms=False):
    folder=Path(folder)
    if folder.exists(): raise FileExistsError(f'Refusing to overwrite {folder}')
    receiver_lists=receivers if isinstance(receivers,list) else [receivers]*len(shots)
    counts=[len(rec) for rec in receiver_lists]
    if len(receiver_lists)!=len(shots) or not counts or min(counts)<1:
        raise ValueError('Expected one nonempty receiver list per shot')
    model=build_model(grid,vp,npml=npml,boundary='cpml',pml_reflection=1e-10,
                      pml_power=3,cpml_kappa_max=1.,cpml_alpha_max=np.pi*10)
    cpml=model.cpml
    az=cpml.a_z.copy(); bz=cpml.b_z.copy()
    az[:npml]=0.; bz[:npml]=1.
    model=replace(model,cpml=replace(cpml,a_z=az,b_z=bz))
    if velocity_gradient_terms:
        model=replace(model,
            gx=correlate1d(vp,D1_COEFFS[grid.order],axis=1,mode='nearest')/(grid.dx*vp),
            gz=correlate1d(vp,D1_COEFFS[grid.order],axis=0,mode='nearest')/(grid.dz*vp))
    geom=build_absorbing_top_geometry(grid,x,surface-z[0])
    layer=normal_geometry(x,z,surface if top_depth is None else np.full_like(surface,top_depth),
                           thickness,grid.dt,float(vp.max()),tangent_ratio=tangent_ratio,side_taper_cells=npml)
    # This implementation requires flat lateral continuations, as in the
    # Canadian production model; arbitrarily tilted CPML corners are rejected.
    side=(abs(model.cpml.a_x)>0)*np.ones_like(vp,dtype=bool)
    overlap=side & (layer['normal_a']!=0)
    if np.any(abs(layer['normal_x'][overlap])>1e-10):
        raise ValueError('Tilted normal/side CPML overlap: extend a flat lateral guard first')
    assert np.all(layer['tangent_a'][overlap]==0)
    if not normal: layer['normal_a'][:]=0.;layer['normal_b'][:]=1.
    for sh in shots:
        assert layer['normal_a'][sh.iz,sh.ix]==0,'Source is inside PML'
    for rec in receiver_lists:
        assert np.all(layer['normal_a'][rec[:,0],rec[:,1]]==0),'Receiver inside PML'
    info=dict(boundary='terrain-following local-normal CFS-MPML' if tangent_ratio else 'local-normal CFS-CPML',scope='forward-only; inversion disabled',
              grid_nz_nx=[grid.nz,grid.nx],dx_m=grid.dx,dz_m=grid.dz,
              dt_s=grid.dt,nt=grid.nt,time_s=float(grid.t[-1]),nshots=len(shots),
              receiver_count=counts[0] if len(set(counts))==1 else None,receiver_counts=counts,max_abs_offset_m=None,
              source_x_m=[float(x[s.ix]) for s in shots],source_z_m=[float(z[s.iz]) for s in shots],
              layer_ramp_thickness_m=thickness,power=3,alpha_max_per_s=float(np.pi*10),
              nominal_design_reflection=1e-6,
              tangent_damping_ratio=tangent_ratio,
              note='Design reflection is not a measured error. No mute, filter, AGC or time gain.',
              normal_coefficient_hash=hashlib.sha256(layer['normal_a'].tobytes()).hexdigest())
    info.update(extra or {})
    inversion_model = model
    if inversion_vp is not None:
        # Retain the fixed absorbing operator; only the inversion medium changes.
        inv = np.asarray(inversion_vp, dtype=np.float64)
        if inv.shape != vp.shape or not np.isfinite(inv).all() or np.min(inv) <= 0:
            raise ValueError('Invalid inversion velocity')
        gx = (correlate1d(inv, D1_COEFFS[grid.order], axis=1, mode='nearest') / (grid.dx*inv)
              if velocity_gradient_terms else np.zeros_like(inv))
        gz = (correlate1d(inv, D1_COEFFS[grid.order], axis=0, mode='nearest') / (grid.dz*inv)
              if velocity_gradient_terms else np.zeros_like(inv))
        inversion_model = replace(model, velocity=inv, gx=gx, gz=gz)
    export_hybrid_case(folder,grid=grid,geometry=geom,true_model=model,inversion_model=inversion_model,
                      true_rx=rx,true_rz=rz,shots=shots,receiver_lists=receiver_lists,
                      checkpoint_interval=checkpoint_interval,wavefield_dtype=derivative_dtype,source_description=info)
    for key in ('normal_x','normal_z','normal_a','normal_b','tangent_a','tangent_b'):
        layer[key].astype(np.float64).tofile(folder/'static'/f'{key}.f64')
    np.savez_compressed(folder/'geometry.npz',x=x,z=z,surface=surface,
                        **receiver_coordinates(x, z, receiver_lists),
                        source_x=info['source_x_m'],source_z=info['source_z_m'],
                        sigma=layer['sigma'].astype(np.float32),vp=vp.astype(np.float32))
    (folder/'preview_metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def prepare_canadian(folder,thickness=450.,tangent_ratio=0.05,fpeak=10.,derivative_dtype=np.float32,
                     profile='five_short',source_gridpoint=2,snapshots=True,receiver_gridpoint=2,
                     inversion_sigma_grid=0.,velocity_gradient_terms=False,initial_reflectivity='zero'):
    require_hpc()
    if initial_reflectivity not in ('zero', 'gardner'):
        raise ValueError('Unknown initial reflectivity')
    source_parameters=source_spec(fpeak)
    source=PKG/'data/canadian_foothills_15m/canadian_foothills_15m_fields.npz'
    with np.load(source) as d:
        h=d['surface_depth_m']; v0=d['vp_true_mps'].astype(float); rho0=d['rho_kgm3'].astype(float)
        first=d['first_subsurface_iz']; mask=d['active_mask']
    # Keep the original side/bottom 30-cell guard + 30-cell CPML. Add enough
    # top space for a full normal ramp at the highest terrain point, plus guard.
    pad=max(0,int(np.ceil((thickness+90-h.min())/15)))
    padding=((pad,60),(60,60))
    vp=np.pad(v0,padding,mode='edge');rho=np.pad(rho0,padding,mode='edge')
    if inversion_sigma_grid < 0 or not np.isfinite(inversion_sigma_grid):
        raise ValueError('Invalid inversion smoothing sigma')
    inversion_vp = (np.pad(gaussian_filter(v0, sigma=inversion_sigma_grid, mode='nearest', truncate=4.),
                          padding, mode='edge') if inversion_sigma_grid else None)
    if not np.all(np.isfinite(vp)) or np.min(vp)<=0 or float(np.max(vp))*.0005*np.sqrt(2.)/15.>0.35:
        raise ValueError('Invalid velocity or paper CFL limit exceeded')
    grid=Grid(nx=vp.shape[1],nz=vp.shape[0],nt=12001,dx=15.,dz=15.,dt=.0005,order=4)
    x=(np.arange(grid.nx)-60)*15.;z=(np.arange(grid.nz)-pad)*15.
    surface=np.pad(h,(60,60),mode='edge')
    _,rx,rz=compute_impedance_reflectivity(None,grid,vp,rho)
    support=np.zeros_like(vp,dtype=bool);support[pad:pad+667,60:1728]=mask
    rx[~support]=0.;rz[~support]=0.
    shots,receivers,acquisition=build_acquisition(grid,first,top_pad=pad,fpeak=fpeak,profile=profile,
                                                source_gridpoint=source_gridpoint,
                                                receiver_gridpoint=receiver_gridpoint)
    info=export_case(folder,grid,x,z,surface,vp,rx,rz,shots,receivers,thickness,
                     tangent_ratio=tangent_ratio,derivative_dtype=derivative_dtype,inversion_vp=inversion_vp,
                     velocity_gradient_terms=velocity_gradient_terms,
                     extra=dict(**acquisition,model_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                **source_parameters,top_padding_cells=pad,
                                physical_grid_nz_nx=[667,1668],
                                source_receiver_subsurface_gridpoint=(
                                    source_gridpoint if source_gridpoint==receiver_gridpoint
                                    and profile!='middle_horizontal' else None),
                                source_subsurface_gridpoint=source_gridpoint,
                                receiver_subsurface_gridpoint=receiver_gridpoint,
                                inversion_vp_smoothing_sigma_grid=float(inversion_sigma_grid),
                                velocity_gradient_terms=bool(velocity_gradient_terms),
                                paper_section=('Paper physical model/wavelet; revised interior sources and one-spacing offsets'
                                    if profile=='five_short' else
                                    'Paper physical model/wavelet; middle shot and horizontal source/receiver line'
                                    if profile=='middle_horizontal' else
                                    'Paper physical model/wavelet; three quarter sources and one-spacing offsets'
                                    if profile=='three_short' else
                                    'Paper physical model/wavelet; 60 interior sources at iL/61 and one-spacing offsets'
                                    if profile=='sixty_short' else
                                    '48 sources every 510 m; maximum horizontal offset 510 m'
                                    if profile=='fortyeight_short' else
                                    '48 sources every 510 m; maximum horizontal offset 1020 m'
                                    if profile=='fortyeight_1020' else
                                    '48 sources every 510 m; full physical receiver line'
                                    if profile=='fortyeight_full' else
                                    'Paper physical model/wavelet; 60 interior sources at iL/61 and 300 m absolute horizontal offsets'
                                    if profile=='sixty_offset300' else
                                    'Paper physical model/wavelet; 60 interior sources and 1.05 nominal shot spacings of offset'
                                    if profile=='sixty_offset105' else
                                    'Paper physical model/wavelet; 60 interior sources at iL/61 and full physical receiver line'
                                    if profile=='sixty_full' else
                                    'Paper physical model/wavelet; five sources at iL/6 and full physical receiver line'
                                    if profile=='five_full' else
                                    'Paper physical model/wavelet; two interior sources and full offsets'),
                                medium_above_surface='Same column-wise continuation and zero R as legacy control'))
    if initial_reflectivity == 'gardner':
        from topopml5.initial_model import velocity_reflectivity, save_initial_reflectivity
        if inversion_vp is None:
            raise ValueError('Gardner suite requires a smoothed background')
        fields = velocity_reflectivity(grid, inversion_vp, support)
        save_initial_reflectivity(folder, fields, inversion_sigma_grid,
                                  'Existing column/edge continuation; no IBM; zero R above surface')
    snapshot_shot=(len(shots)+1)//2
    if snapshots:
        info['wavefield_snapshots']=dict(shot=snapshot_shot,every_steps=2000,times_s=[1.,2.,3.,4.,5.,6.],
            dtype='float32',layout='z,x including the above-surface PML',time_level='before advance; same as receivers')
        (Path(folder)/'snapshot_config.txt').write_text(f'{snapshot_shot} 2000\n')
    else:
        info['wavefield_snapshots']=dict(enabled=False)
    (Path(folder)/'preview_metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    return info


def run(folder,threads=4,shot=None):
    require_hpc()
    folder=Path(folder)
    if (folder/'REJECTED.md').exists():raise RuntimeError('Rejected trial; prepare a new case instead')
    cmd=[str(PKG/'build/canadian5_normal_cpml'),'--case',str(folder),'--mode','generate-observed']
    if shot is not None: cmd+=['--shot',str(shot-1)]
    env=os.environ.copy();env['OMP_NUM_THREADS']=str(threads)
    stamp=f'shot{shot}' if shot is not None else 'all'
    provenance=dict(executable_sha256=hashlib.sha256((PKG/'build/canadian5_normal_cpml').read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256((PKG/'topopml5/normal_cpml.cpp').read_bytes()).hexdigest(),
                    command=cmd,threads=threads)
    (folder/f'run_{stamp}_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    with (folder/f'run_{stamp}.log').open('w') as log:
        subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
