"""Complete-state, objective-gradient, replay and MPI validation."""
import shutil
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from topopml5.run_preview import require_hpc, export_case, run, Grid, Shot, ricker
from fwii2024.hybrid_stage4 import HybridBackendRunner, export_hybrid_case
from run_topography_lbfgs_stage4 import (build_sampled_piecewise_linear_immersed_topography,
    build_topographic_absorbing_model, apply_coefficient_extension)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def runner(folder, mpi=1, threads=2, ranks_per_node=None, ranks_per_package=None):
    return HybridBackendRunner(executable=ROOT/'build/canadian5_normal_cpml', case_dir=folder,
        mpi_ranks=mpi, omp_threads=threads, launcher='mpirun' if mpi>1 else 'serial',
        ranks_per_node=mpi if ranks_per_node is None else ranks_per_node,
        ranks_per_package=ranks_per_package,
        report_bindings=False, extra_mpi_args=['--nooversubscribe'])


def tiny_case(folder, kind, source_gridpoint=2, receiver_gridpoint=2, velocity_gradient_terms=False, nshots=2,
              *, executable=None, vz_fixture=False, observation_source=None):
    # An explicitly supplied test executable permits only this fixed, two-shot
    # 81x81x801 case locally.
    if executable is not None and nshots != 2:
        raise ValueError('Local executable override is limited to the fixed two-shot tiny case')
    g = Grid(nx=81,nz=81,nt=1201 if vz_fixture else 801,dx=15.,dz=15.,dt=.0005,order=4)
    x = g.x-600.; z=g.z
    h=np.full(g.nx,307.5)
    if kind=='slope': h+=.2*np.clip(x,-300,300)
    if kind in ('curved','free_surface'): h+=60*np.sin(2*np.pi*np.clip(x,-300,300)/600)
    h=(np.rint((h+7.5)/15)-.5)*15
    vp=np.broadcast_to(3600+.1*x,(g.nz,g.nx)).copy()
    iz,ix=np.indices(vp.shape)
    truthx=3e-4*np.exp(-((ix-35)**2+(iz-40)**2)/70)
    truthz=-4e-4*np.exp(-((ix-48)**2+(iz-45)**2)/90)
    first=np.floor(h/15).astype(int)+1
    w=ricker(g.t,15.,.175);w/=abs(w).max()
    if nshots not in (2,5,12,48,60):
        raise ValueError('Tiny validation supports two, five, twelve, forty-eight or sixty shots')
    positions=(32,48) if nshots==2 else np.linspace(26,54,nshots,dtype=int)
    shots=[Shot(iz=int(first[i]+source_gridpoint-1),ix=int(i),wavelet=w.copy()) for i in positions]
    # Deliberately duplicate a receiver to check scatter-add injection.
    ri=np.r_[np.arange(25,56),40];rec=np.column_stack([first[ri]+receiver_gridpoint-1,ri])
    if kind!='free_surface':
        export_case(folder,g,x,z,h,vp,truthx,truthz,shots,rec,180.,npml=6,
                    tangent_ratio=.05,derivative_dtype=np.float64,checkpoint_interval=31,
                    velocity_gradient_terms=velocity_gradient_terms)
    else:
        cfg=json.loads((ROOT/'configs/medium.json').read_text())
        cfg.update(fpeak=15.,cpml_alpha_max=np.pi*10,upper_boundary='free_surface')
        args=SimpleNamespace(**cfg)
        geometry,_=build_sampled_piecewise_linear_immersed_topography(args,g,x,h,0,0)
        v=apply_coefficient_extension(geometry,vp)
        model=build_topographic_absorbing_model(args,g,v,6)
        truthx[~geometry.active]=0.;truthz[~geometry.active]=0.
        export_hybrid_case(folder,grid=g,geometry=geometry,true_model=model,inversion_model=model,
            true_rx=truthx,true_rz=truthz,shots=shots,receiver_lists=[rec]*nshots,
            checkpoint_interval=31,wavefield_dtype=np.float64)
        (folder/'legacy_boundary.txt').write_text('free_surface\n')
    # Exercise the squared data-weight factor, including exactly zero weights.
    for j in range(nshots):
        wt=.2+.8*np.sin(np.arange(g.nt)[:,None]*.012+np.arange(len(rec))[None,:]*.03)**2
        wt[:20]=0.;p=folder/'static/data_weights'/f'shot_{j:04d}.f64'
        p.parent.mkdir(exist_ok=True);wt.astype(np.float64).tofile(p)
    meta=folder/'case.meta'
    lines=meta.read_text().splitlines()
    lines=[('data_weight_mode=provided' if s.startswith('data_weight_mode=') else s) for s in lines]
    if not any(s.startswith('data_weight_mode=') for s in lines): lines.append('data_weight_mode=provided')
    meta.write_text('\n'.join(lines)+'\n')
    if observation_source is not None:
        shutil.copytree(observation_source/'observed',folder/'observed')
        return truthx,truthz
    if executable is None:
        run(folder,threads=2)
    else:
        with (folder/'run_tiny.log').open('w') as log:
            result=subprocess.run([str(Path(executable).resolve()),'--case',str(folder),'--mode','generate-observed'],
                                  env=dict(os.environ,OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE'),
                                  stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Tiny observed generation failed: '+(folder/'run_tiny.log').read_text()[-3000:])
    observed=folder/'observed';observed.mkdir()
    for j in range(nshots):
        (observed/f'shot_{j:04d}.f64').write_bytes((folder/f'normal_observed/shot_{j+1}.f64').read_bytes())
    return truthx,truthz


def validate_one(folder, kind, mpi_ranks=5, source_gridpoint=2, receiver_gridpoint=2,
                 velocity_gradient_terms=False, nshots=2, ranks_per_node=None,
                 mpi_threads=2, ranks_per_package=None):
    tx,tz=tiny_case(folder,kind,source_gridpoint,receiver_gridpoint,velocity_gradient_terms,nshots);r=runner(folder)
    env=dict(os.environ,OMP_NUM_THREADS='2')
    subprocess.run([str(ROOT/'build/canadian5_check_state_transpose'),str(folder),
                    str(folder/'state_transpose.json')],env=env,check=True)
    active=np.fromfile(folder/'static/active.u8',np.uint8).reshape(r.shape).astype(bool)
    mask=active.copy();mask[:8]=False;mask[-8:]=False;mask[:,:8]=False;mask[:,-8:]=False
    rng=np.random.default_rng(20261019)
    mx=.2*tx;mz=.2*tz
    index=0
    def evaluate(x,z):
        nonlocal index
        out=r.evaluate(x,z,work_dir=folder/'checks'/f'eval_{index:03d}',log_path=folder/'evaluation.log')
        index+=1
        if not np.isfinite(out.objective) or not np.isfinite(out.gradient_rx).all() or not np.isfinite(out.gradient_rz).all():
            raise RuntimeError('Nonfinite objective or gradient')
        return out
    baseline=evaluate(mx,mz)
    report={'kind':kind,'state_transpose':json.loads((folder/'state_transpose.json').read_text()),
            'finite_difference':{},'checkpoint_replay':{},'passed':False}
    directions=[]
    for name in ('rx','rz','joint'):
        dx=gaussian_filter(rng.standard_normal(r.shape),2)*mask
        dz=gaussian_filter(rng.standard_normal(r.shape),2)*mask
        dx*=1e-4/max(abs(dx).max(),1e-30);dz*=1e-4/max(abs(dz).max(),1e-30)
        if name=='rx': dz.fill(0.)
        if name=='rz': dx.fill(0.)
        analytic=float(np.sum(baseline.gradient_rx*dx)+np.sum(baseline.gradient_rz*dz))
        if not np.isfinite(analytic) or abs(analytic)<1e-14: raise RuntimeError('Degenerate gradient-test direction')
        rows=[]
        for eps in (.01,.003):
            plus=evaluate(mx+eps*dx,mz+eps*dz).objective
            minus=evaluate(mx-eps*dx,mz-eps*dz).objective
            fd=(plus-minus)/(2*eps)
            err=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-30)
            rows.append(dict(epsilon=eps,finite_difference=fd,adjoint=analytic,relative_error=err))
        report['finite_difference'][name]=rows
        save(folder/'gradient_checks.json',report)
        if not all(np.isfinite(v['relative_error']) for v in rows) or min(v['relative_error'] for v in rows)>1e-5:
            raise RuntimeError(f'Gradient failed for {kind}/{name}')
        directions.append((dx,dz,analytic))
    dx,dz,analytic=directions[-1];remainders=[]
    for eps in (.8,.4,.2,.1):
        value=evaluate(mx+eps*dx,mz+eps*dz).objective
        remainders.append(abs(value-baseline.objective-eps*analytic))
    orders=np.log2(np.asarray(remainders[:-1])/np.maximum(remainders[1:],1e-300))
    report['taylor']={'epsilons':[.8,.4,.2,.1],'remainders':remainders,'orders':orders.tolist()}
    if not np.isfinite(orders).all() or np.count_nonzero((orders>1.8)&(orders<2.2))<2:
        save(folder/'gradient_checks.json',report);raise RuntimeError('Taylor order failed: '+kind)
    meta=folder/'case.meta';original=meta.read_text()
    for interval in (17,192):
        meta.write_text(original.replace('checkpoint_interval=31','checkpoint_interval='+str(interval)))
        trial=evaluate(mx,mz)
        gxerr=float(np.linalg.norm(trial.gradient_rx-baseline.gradient_rx)/max(np.linalg.norm(baseline.gradient_rx),1e-30))
        gzerr=float(np.linalg.norm(trial.gradient_rz-baseline.gradient_rz)/max(np.linalg.norm(baseline.gradient_rz),1e-30))
        report['checkpoint_replay'][str(interval)]={'rx_relative_error':gxerr,'rz_relative_error':gzerr}
        if not np.isfinite([gxerr,gzerr]).all() or max(gxerr,gzerr)>1e-10: raise RuntimeError('Checkpoint replay failed')
    meta.write_text(original)
    parallel=runner(folder,mpi=mpi_ranks,threads=mpi_threads,ranks_per_node=ranks_per_node,
                    ranks_per_package=ranks_per_package).evaluate(
        mx,mz,work_dir=folder/'mpi_check',log_path=folder/'mpi.log')
    mpi_errors=[abs(parallel.objective-baseline.objective)/max(abs(baseline.objective),1e-30)]
    for a,b in ((parallel.gradient_rx,baseline.gradient_rx),(parallel.gradient_rz,baseline.gradient_rz)):
        mpi_errors.append(float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)))
    report[f'mpi_1_vs_{mpi_ranks}_relative_errors']=mpi_errors
    if not np.isfinite(mpi_errors).all() or max(mpi_errors)>1e-10: raise RuntimeError('MPI reduction mismatch')
    # Observed-generation and inversion-forward modes must be the same map.
    full=r.forward_shot(0,tx,tz,work_dir=folder/'true_forward_check',log_path=folder/'evaluation.log')
    obs=r.load_observed_shot(0)
    parity=float(np.linalg.norm(full-obs)/max(np.linalg.norm(obs),1e-30))
    report['true_forward_relative_error']=parity
    if not np.isfinite(parity) or parity>1e-12: raise RuntimeError('Forward mode mismatch')
    report['passed']=True;save(folder/'gradient_checks.json',report)
    return report
