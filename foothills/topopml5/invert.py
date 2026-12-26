"""Attach matching observations, check the gradient and plot each update."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from topopml5.run_preview import require_hpc
from topopml5.validate_adjoint import save, runner
from topopml5.acquisition import CASES, acquisition_spec, source_spec
from topopml5.inversion_guard import sha, case_digest
from topopml5.iteration_synthetic import save_iteration_synthetic
from topopml5.model_errors import ModelErrorRecorder
from topopml5.initial_model import load_initial_reflectivity
from topopml5.regularization_spec import validate_regularization
from topopml5.joint_sparse import JointSparse
from fwii2024.initial_reflectivity import pack_reflectivity, unpack_reflectivity


def attach_observed(new, old):
    """Refuse stale geometry/coefficients/wavelets; do not modify old results."""
    current={p.relative_to(new/'static') for p in (new/'static').rglob('*') if p.is_file()}
    previous={p.relative_to(old/'static') for p in (old/'static').rglob('*') if p.is_file()}
    if current!=previous: raise ValueError('Exported static file sets differ from the forward job')
    hashes={}
    for relative in sorted(current):
        first=new/'static'/relative;second=old/'static'/relative
        digest=sha(first)
        if digest!=sha(second): raise ValueError('Forward/inversion operator input mismatch: '+str(relative))
        hashes[str(relative)]=digest
    for name in ('legacy_boundary.txt',):
        a,b=new/name,old/name
        if a.exists()!=b.exists() or (a.exists() and a.read_bytes()!=b.read_bytes()):
            raise ValueError('Different boundary implementation marker')
    meta=json.loads((new/'preview_metadata.json').read_text())
    target=new/'observed';target.mkdir()
    files=[]
    for shot in range(1,len(meta['receiver_counts'])+1):
        source=old/'normal_observed'/f'shot_{shot}.f64'
        dest=target/f'shot_{shot-1:04d}.f64'
        if source.stat().st_size!=meta['nt']*meta['receiver_counts'][shot-1]*8:
            raise ValueError('Incomplete original observation: '+str(source))
        digest=sha(source);shutil.copyfile(source,dest)
        if sha(dest)!=digest: raise RuntimeError('Observation changed during copy')
        files.append(dict(shot=shot,source=str(source),sha256=digest,bytes=dest.stat().st_size))
    save(new/'observation_provenance.json',dict(static_sha256=hashes,observations=files,
                                              note='Copied full float64 data; source run unchanged'))


def case_runner(folder):
    config=json.loads((folder/'inversion_config.json').read_text())
    placement={key:config[key] for key in ('ranks_per_node','ranks_per_package') if key in config}
    return runner(folder,mpi=config['mpi_ranks'],threads=config['omp_threads'],**placement)


def production_preflight(folder):
    out=folder/'preflight'
    if out.exists(): raise FileExistsError(out)
    out.mkdir()
    fingerprint=case_digest(folder)
    r=case_runner(folder)
    with np.load(folder/'inversion_setup.npz') as setup: mask=setup['update_mask']
    config=json.loads((folder/'inversion_config.json').read_text())
    initial_rx,initial_rz=load_initial_reflectivity(folder,r.shape,config)
    sparse_spec=validate_regularization(config.get('regularization'))
    filter_options={}
    if config.get('multiscale'):
        from topopml5.multiscale_spec import validate_multiscale
        spec=validate_multiscale(config['multiscale'])
        filter_options={'time_filter':spec['stages'][0]['time_filter']}
    offsets = bool(config.get('offset_diagnostic_iterations'))
    result=r.evaluate(initial_rx,initial_rz,work_dir=out/'base',log_path=out/'backend.log',
                      **filter_options,**({'trace_energies': True} if offsets else {}))
    if offsets:
        from topopml5.full48_diagnostics import read_offset_bins
        from topopml5.multiscale_invert import write_table
        write_table(folder/'offset_residual_000.csv',read_offset_bins(folder,out/'base',result))
    if not np.isfinite(result.objective) or result.objective<=0: raise RuntimeError('Invalid initial objective')
    report={'passed':False,'objective':result.objective,'directions':{},
            'initial_reflectivity':config.get('initial_reflectivity','zero'),
            'case_digest':fingerprint,
            'case_meta_sha256':sha(folder/'case.meta'),
            'executable_sha256':sha(ROOT/'build/canadian5_normal_cpml')}
    if 'observed_boundary' in config:
        observed = config['observed_boundary']
        info = result.backend_stats['time_filter']
        corners = filter_options.get('time_filter') or {}
        if set(corners) == {'pass_hz','stop_hz'}:
            from topopml5.multiscale_spec import check_common_taper
            check_common_taper(info, corners)
            if f'observed_boundary={observed}' not in (folder/'case.meta').read_text().splitlines():
                raise RuntimeError('Observed boundary differs from the frozen case')
            report['filter_scope'] = 'common FS/AB'
        elif info['boundary'] != observed:
            raise RuntimeError(f"Applied {info['boundary']} shaping to {observed} observations")
        report.update(observed_boundary=observed, modeling_boundary=config['boundary'],
                      filtered_observed_energy=float(result.data_norm))
    if filter_options:
        report.update(multiscale=config['multiscale'],time_filter=filter_options['time_filter'],
                      scope='First-stage full-geometry gradient; all bands additionally checked on tiny FS/AB models')
    sparse=JointSparse(mask,sparse_spec,result.objective) if sparse_spec else None
    if sparse:
        penalty,gx,gz=sparse.evaluate(initial_rx,initial_rz)
        report.update(regularization=sparse_spec,initial_data_objective=result.objective,
                      initial_terms=sparse.terms(result.objective,penalty),total_directions={})
    rng=np.random.default_rng(20261019)
    for component,gradient in (('rx',result.gradient_rx),('rz',result.gradient_rz)):
        direction=gaussian_filter(rng.standard_normal(r.shape),3)*mask
        # Add a gradient-aligned component to avoid nearly orthogonal directions.
        direction/=max(abs(direction).max(),1e-30)
        active_gradient=gradient*mask
        direction+=active_gradient/max(abs(active_gradient).max(),1e-30)
        direction*=1e-4/max(abs(direction).max(),1e-30)
        analytic=float(np.sum(gradient*direction));rows=[]
        if sparse:
            total_analytic=analytic+float(np.dot(gx if component=='rx' else gz,direction[mask]))
            total_rows=[]
        if not np.isfinite(analytic) or abs(analytic)<1e-20: raise RuntimeError('Degenerate production gradient')
        for eps in (.01,.003):
            values=[];total_values=[]
            for sign in (1,-1):
                rx=initial_rx+sign*eps*direction if component=='rx' else initial_rx
                rz=initial_rz+sign*eps*direction if component=='rz' else initial_rz
                trial=r.evaluate(rx,rz,work_dir=out/f'{component}_{eps}_{sign}',log_path=out/'backend.log',**filter_options)
                values.append(trial.objective)
                if sparse:
                    trial_penalty,_,_=sparse.evaluate(rx,rz)
                    total_values.append(sparse.terms(trial.objective,trial_penalty)['total_objective'])
            fd=(values[0]-values[1])/(2*eps)
            error=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-30)
            rows.append(dict(epsilon=eps,finite_difference=fd,adjoint=analytic,relative_error=error))
            if sparse:
                total_fd=(total_values[0]-total_values[1])/(2*eps)
                total_error=abs(total_fd-total_analytic)/max(abs(total_fd),abs(total_analytic),1e-30)
                total_rows.append(dict(epsilon=eps,finite_difference=total_fd,
                                       adjoint=total_analytic,relative_error=total_error))
        if sparse: report['total_directions'][component]=total_rows
        report['directions'][component]=rows;save(out/'checks.json',report)
        if not all(np.isfinite(v['relative_error']) for v in rows) or min(v['relative_error'] for v in rows)>1e-4:
            raise RuntimeError('Full Canadian gradient preflight failed: '+component)
        if sparse and (not all(np.isfinite(v['relative_error']) for v in total_rows)
                       or min(v['relative_error'] for v in total_rows)>1e-4):
            raise RuntimeError('Joint-sparse total-objective preflight failed: '+component)
    if fingerprint!=case_digest(folder): raise RuntimeError('Inputs changed during production preflight')
    report['passed']=True;save(out/'checks.json',report)


def plot_models(folder, rx, rz, iteration, *, initial_preview=False):
    with np.load(folder/'inversion_setup.npz') as a: x,z,h=a['x'],a['z'],a['surface']
    ix=np.flatnonzero((x>=0)&(x<=25005));iz=np.flatnonzero((z>=0)&(z<=9990))
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharex=True,sharey=True,layout='constrained')
    limits=(.002,.002) if initial_preview else (.0025,.003)
    for ax,field,limit,label in zip(axs,(rx,rz),limits,(r'$R_x$',r'$R_z$')):
        values=field[np.ix_(iz,ix)].copy();values[z[iz,None]<h[None,ix]]=np.nan
        im=ax.imshow(values,extent=[0,25.005,9.99,0],cmap='gray',vmin=-limit,vmax=limit,aspect='auto')
        ax.fill_between(x[ix]/1000,0,h[ix]/1000,color='.92');ax.plot(x[ix]/1000,h[ix]/1000,'k',lw=.7)
        ax.set(xlabel='Horizontal distance (km)',title=label)
        fig.colorbar(im,ax=ax,label=r'$\mathrm{m}^{-1}$')
    axs[0].set_ylabel('Depth (km)')
    if initial_preview:
        fig.savefig(folder/'initial_reflectivity.png',dpi=180)
    else:
        destination=folder/'iteration_models'/f'model_iter_{iteration:03d}.png'
        destination.parent.mkdir(exist_ok=True);fig.savefig(destination,dpi=180)
        fig.savefig(folder/'latest_model.png',dpi=180)
    plt.close(fig)
