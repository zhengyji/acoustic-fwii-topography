"""Frequency continuation with independent L-BFGS histories and raw-data diagnostics.

The caller must verify the immutable numerical-validation gate first. Truth is
used only for diagnostic NCC; it never selects a step, band, or stopping point.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from fwii2024.initial_reflectivity import pack_reflectivity, unpack_reflectivity
from topopml5.initial_model import load_initial_reflectivity
from topopml5.iteration_synthetic import save_iteration_synthetic
from topopml5.model_errors import ModelErrorRecorder
from topopml5.multiscale_spec import BROAD_OPERATOR, LEGACY_BROAD_OPERATOR, SHORT48_REVISION, FIXED48_REVISION, BUTTER48_REVISION, TAPER48_REVISION, validate_multiscale
from topopml5.regularization_spec import validate_regularization
from topopml5.validate_adjoint import save


def write_table(path, rows):
    path=Path(path)
    if not rows:
        return
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def plot_diagnostics(folder, history, stage_results):
    """Do not connect differently filtered objectives as a single loss curve."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    it=[row['iteration'] for row in history]
    axes[0].plot(it,[row['joint_ncc'] for row in history],color='#1766a1')
    axes[1].semilogy(it,[row['normalized_objective'] for row in history],color='#1766a1')
    axes[0].set_ylabel('Joint NCC')
    axes[1].set_ylabel('Full-band data objective / initial full-band objective')
    for ax in axes:
        ax.set_xlabel('Accepted iteration (iteration zero excluded)');ax.grid(alpha=.2)
        for stage in stage_results[1:]:
            ax.axvline(stage['start_iteration']+.5,color='.65',ls=':',lw=.8)
    fig.savefig(folder/'multiscale_curves.png',dpi=160);plt.close(fig)


def invert_multiscale(folder, config, runner, plot_models, *, optimizer=minimize, on_update=None):
    folder=Path(folder)
    spec=validate_multiscale(config['multiscale'])
    offset_steps = config.get('offset_diagnostic_iterations', ())
    if offset_steps:
        from topopml5.full48_diagnostics import read_offset_bins
        if spec['revision'] != BROAD_OPERATOR:
            raise ValueError('Offset diagnostics require the fixed matched band')
    strict=bool(spec.get('strict_accepted_iterations'))
    if validate_regularization(config.get('regularization')):
        raise ValueError('This multiscale comparison does not include regularization')
    if (folder/'history.json').exists() or (folder/'checkpoints').exists():
        raise RuntimeError('Refusing to overwrite/restart this inversion')
    if sum(stage['maxiter'] for stage in spec['stages'])!=config['maxiter']:
        raise ValueError('Stage iteration budgets differ from total maxiter')
    (folder/'checkpoints').mkdir()
    with np.load(folder/'inversion_setup.npz') as setup:
        mask=setup['update_mask']
    initial_rx,initial_rz=load_initial_reflectivity(folder,runner.shape,config)
    scale=config['model_scale']
    x=pack_reflectivity(initial_rx,initial_rz,mask,scale)
    metrics=ModelErrorRecorder(folder,runner.shape,include_ncc=True)
    history=[];evaluations=[];stages=[];fullband_initial=None

    def unpack(v):
        return unpack_reflectivity(v,initial_rx,initial_rz,mask,scale)

    def snapshot(v, iteration, values):
        rx,rz=unpack(v)
        target=folder/'checkpoints'/f'checkpoint_iter_{iteration:03d}.npz'
        temporary=target.with_name(target.stem+'.tmp.npz')
        np.savez_compressed(temporary,rx=rx,rz=rz,iteration=iteration,**values)
        temporary.replace(target)
        measured=metrics.record(iteration,rx,rz,values['objective'],values['normalized_objective'],target)
        if plot_models is not None:
            plot_models(folder,rx,rz,iteration)
        return target,measured

    for stage_index,stage in enumerate(spec['stages'],1):
        # Both the value/gradient cache AND the L-BFGS memory are stage-local.
        cache={};stage_initial=None;start_iteration=len(history);last_accepted=x.copy()
        stage_record=dict(stage=stage_index,name=stage['name'],time_filter=stage['time_filter'],
                          maxiter=stage['maxiter'],start_iteration=start_iteration,status='running')
        stages.append(stage_record)

        def evaluate(v):
            nonlocal fullband_initial,stage_initial
            capture = len(history)+1 in offset_steps
            if ('x' in cache and np.array_equal(cache['x'],v)
                    and (not capture or 'offset_bins' in cache)):
                return cache['filtered'],cache['g']
            rx,rz=unpack(v)
            work_dir=folder/'evaluations'/f'eval_{len(evaluations):04d}'
            # A line search can evaluate several trial models. Keep energy bins
            # alongside the matching cached model until the optimizer accepts it.
            result=runner.evaluate(rx,rz,work_dir=work_dir,
                                   log_path=folder/'backend.log',time_filter=stage['time_filter'],
                                   **({'trace_energies':True} if capture else {}))
            if capture:
                cache['offset_bins'] = read_offset_bins(folder,work_dir,result)
            filtered=float(result.objective)
            raw=float(result.backend_stats['raw_objective'])
            g=scale*np.r_[result.gradient_rx[mask],result.gradient_rz[mask]]
            if strict:
                # The SU-windowed 5-Hz FS gather has very little absolute energy.
                # Normalize value AND gradient by the fixed, stage-specific observed energy over all shots.
                denom=float(result.data_norm)
                if not np.isfinite(denom) or denom<=0: raise RuntimeError('Invalid stage observed energy')
                if not np.isclose(denom,stage_record.setdefault('observed_energy',denom),rtol=1e-12,atol=0):
                    raise RuntimeError('Observed stage denominator changed')
                filtered/=denom
                g/=denom
            if not np.isfinite([filtered,raw]).all() or min(filtered,raw)<0 or not np.isfinite(g).all():
                raise RuntimeError('Nonfinite/negative multiscale objective or gradient')
            if fullband_initial is None:
                fullband_initial=raw
                if raw<=0:
                    raise RuntimeError('Initial full-band objective must be positive')
            if stage_initial is None:
                stage_initial=filtered
                if filtered<=0:
                    raise RuntimeError('Initial stage objective must be positive')
                stage_record.update(initial_filtered_objective=filtered,initial_fullband_objective=raw)
                save(folder/'stage_results.json',stages)
            values=dict(objective=raw,normalized_objective=raw/fullband_initial,
                        filtered_objective=filtered,stage_normalized_objective=filtered/stage_initial,
                        stage=stage_index)
            row=dict(evaluation=len(evaluations),**values,gradient_inf=float(abs(g).max()),
                     seconds=float(result.wall_seconds))
            evaluations.append(row);save(folder/'evaluation_history.json',evaluations)
            cache.update(x=v.copy(),filtered=filtered,g=g.copy(),values=values)
            print('[multiscale eval]',row,flush=True)
            return filtered,g

        def callback(v):
            nonlocal last_accepted
            _,g=evaluate(v)
            iteration=len(history)+1
            row=dict(iteration=iteration,stage_iteration=iteration-start_iteration,
                     **cache['values'],gradient_inf=float(abs(g).max()))
            checkpoint,measured=snapshot(v,iteration,cache['values'])
            row.update(measured)
            if iteration in offset_steps:
                write_table(folder/f'offset_residual_{iteration:03d}.csv',cache.pop('offset_bins'))
            if config.get('save_middle_synthetic_each_iteration',False):
                entry=save_iteration_synthetic(folder,runner,iteration,checkpoint,
                                               shot_index=config['saved_shot_number']-1)
                row['d_syn_file']=entry['file']
            history.append(row)
            last_accepted=v.copy()
            save(folder/'history.json',history)
            save(folder/'multiscale_history.json',history)
            write_table(folder/'multiscale_history.csv',history)
            # Live NCC survives partial jobs; full postprocessing also verifies hashes.
            ncc_rows=[{k:r[k] for k in ('iteration','stage','rx_ncc','rz_ncc','joint_ncc',
                                      'objective','normalized_objective')} for r in history]
            save(folder/'ncc_live_history.json',ncc_rows)
            write_table(folder/'ncc_live_history.csv',ncc_rows)
            plot_diagnostics(folder,history,stages)
            if on_update is not None:
                on_update(iteration)
            print('[multiscale accepted]',row,flush=True)

        evaluate(x)
        if stage_index==1:
            snapshot(x,0,cache['values'])
            save(folder/'multiscale_metadata.json',dict(
                specification=spec,initial_fullband_objective=fullband_initial,
                objective_definition='objective/normalized_objective are UNFILTERED weighted J and J/J_initial, comparable across all stages',
                filtered_definition=spec['data_objective'] if strict else 'filtered_objective is 0.5*dt*||W F(d_obs-d_syn)||^2; stage_normalized_objective uses THIS stage starting model',
                gradient_definition='A^T A residual / filtered observed energy' if spec['revision'] in (BROAD_OPERATOR, LEGACY_BROAD_OPERATOR, SHORT48_REVISION, FIXED48_REVISION, BUTTER48_REVISION, TAPER48_REVISION) else 'W F^T F W residual / stage observed energy; final stage raw / raw observed energy' if strict else 'F^T W^2 F residual; zero-pad/crop transpose retained',
                initialization=config.get('initial_reflectivity', 'zero'),
                fixed_background=config.get('background'),
                history='Accepted updates only; global index continuous; optimizer/cache reset at every band',
                iteration_zero='Initial checkpoint and diagnostic table retained, but excluded from plotted curves and best-iteration selection',
                source=f"Unchanged original {spec['source_fpeak_hz']:g} Hz Ricker; filtering changes objective, not generated observations",
                synthetic=('Saved accepted-iteration synthetics are full-band float64' if config.get('save_middle_synthetic_each_iteration') else 'No iteration synthetic exports'),
                ncc='Uncentered zero-lag NCC in physical subsurface; diagnostic only, not an optimization/stopping criterion'))
            if on_update is not None:
                on_update(0)
        options={k:config[k] for k in ('maxls','maxcor','gtol','ftol')}
        options['maxiter']=stage['maxiter']
        result=optimizer(evaluate,x,method='L-BFGS-B',jac=True,callback=callback,options=options)
        accepted=len(history)-start_iteration
        if accepted!=result.nit:
            raise RuntimeError('Stage callback/checkpoint count differs from accepted optimizer iterations')
        evaluate(result.x)
        if not np.array_equal(result.x,last_accepted):
            raise RuntimeError('Final optimizer state differs from last accepted checkpoint')
        x=result.x.copy()
        reached_budget=accepted>=stage['maxiter']
        ok=reached_budget or (result.success and not strict)
        stage_record.update(status='complete' if ok else 'failed',
                            iterations=accepted,end_iteration=len(history),success=bool(result.success),
                            optimizer_status=int(result.status),message=str(result.message),
                            completed_maxiter=reached_budget,**cache['values'])
        save(folder/'stage_results.json',stages)
        if not ok:
            raise RuntimeError('Multiscale stage failed; not silently advancing to next band: '+str(result.message))

    if len(metrics.rows)!=len(history)+1:
        raise RuntimeError('Accepted iteration/model diagnostic count mismatch')
    rx,rz=unpack(x)
    np.savez_compressed(folder/'final_model.npz',rx=rx,rz=rz,iterations=len(history),
                        update_mask=mask,**cache['values'])
    save(folder/'result.json',dict(success=True,status=0,message='All multiscale stages completed',
         iterations=len(history),evaluations=len(evaluations),experiment=config,
         completed_maxiter=all(s['completed_maxiter'] for s in stages),
         stages_completed=len(stages),**cache['values']))
