"""Small FS/curved-AB native adjoint checks for every frequency continuation stage.

No Canadian model is loaded. Each case is fixed to 81x81 grid points, 801 (or 1201) time
samples, two shots, and two OpenMP threads. Observations are generated once per
boundary. All evaluations use the same raw observations and static case files.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fwii2024.hybrid_stage4 import HybridBackendRunner
from topopml5.multiscale_spec import BROAD_OPERATOR, BUTTER_OPERATOR, GAUSSIAN_LOWPASS, LEGACY_BROAD_OPERATOR, check_common_taper, validate_multiscale
from topopml5.run_preview import require_hpc
from topopml5.validate_adjoint import tiny_case, save


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_filters(output, spec, executable=None, *, fs_data_ab_model=False):
    """Return/write checks.json; explicit executable is for fixed tiny tests only."""
    spec = validate_multiscale(spec)
    if executable is None:
        require_hpc()
        executable = ROOT/'build/canadian5_normal_cpml'
    executable = Path(executable).resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    vz=bool(spec.get('strict_accepted_iterations'))
    report = dict(passed=False, multiscale=spec, executable_sha256=_sha(executable),
                  grid_nz_nx=[81,81], nt=1201 if vz else 801, nshots=2, omp_threads=2, cases={})
    save(output/'checks.json', report)
    cases = ['free_surface', 'curved']
    if fs_data_ab_model:
        cases.append('fs_data_ab_model')
    for kind in cases:
        cross = kind == 'fs_data_ab_model'
        folder = output/kind
        truthx, truthz = tiny_case(folder, 'curved' if cross else kind, source_gridpoint=1, receiver_gridpoint=1,
                                  velocity_gradient_terms=True, nshots=2, executable=executable,vz_fixture=vz,
                                  observation_source=output/'free_surface' if cross else None)
        if cross:
            with (folder/'case.meta').open('a') as stream:
                stream.write('observed_boundary=FS\n')
        runner = HybridBackendRunner(executable=executable, case_dir=folder, mpi_ranks=1,
                                     omp_threads=2, launcher='serial', ranks_per_node=1)
        frozen = {str(p.relative_to(folder)): _sha(p) for p in
                  [folder/'case.meta', *sorted((folder/'static').rglob('*'))] if p.is_file()}
        active = np.fromfile(folder/'static/active.u8', np.uint8).reshape(runner.shape).astype(bool)
        mask = active.copy(); mask[:8]=False; mask[-8:]=False; mask[:,:8]=False; mask[:,-8:]=False
        mx, mz = .2*truthx, .2*truthz
        rng = np.random.default_rng(41527)
        directions = {}
        for name in ('rx','rz','joint'):
            dx = gaussian_filter(rng.standard_normal(runner.shape), 2)*mask
            dz = gaussian_filter(rng.standard_normal(runner.shape), 2)*mask
            dx *= 1e-4/max(abs(dx).max(), 1e-30); dz *= 1e-4/max(abs(dz).max(), 1e-30)
            if name == 'rx': dz.fill(0.)
            if name == 'rz': dx.fill(0.)
            directions[name] = (dx, dz)
        case_report = dict(passed=False, stages=[])
        report['cases'][kind] = case_report
        # Include identity even if a future candidate stage list omits it.
        stages = list(spec['stages'])
        if not any(stage['time_filter'] is None for stage in stages):
            stages.append(dict(name='identity_validation', time_filter=None))
        fullband_values = []
        for number, stage in enumerate(stages):
            current_filter = stage['time_filter']
            stage_folder = folder/'evaluations'/f'{number+1:02d}_{stage["name"]}'
            def evaluate(x, z, name):
                with (folder/'driver.log').open('a') as driver_log, redirect_stdout(driver_log):
                    result = runner.evaluate(x, z, work_dir=stage_folder/name,
                                             log_path=folder/'evaluation.log', time_filter=current_filter)
                if not np.isfinite([result.objective,result.data_norm]).all() or not all(
                    np.isfinite(array).all() for array in (result.gradient_rx,result.gradient_rz)):
                    raise RuntimeError('Nonfinite filtered objective/gradient')
                return result
            baseline = evaluate(mx, mz, 'baseline')
            operator = (current_filter or {}).get('operator')
            if set(current_filter or {}) == {'pass_hz','stop_hz'}:
                check_common_taper(baseline.backend_stats['time_filter'], current_filter)
            if operator == BUTTER_OPERATOR:
                info = baseline.backend_stats['time_filter']
                if (info['kind'] != operator or info['order'] != 3 or not info['self_adjoint']
                        or info['cutoff_hz'] != current_filter['cutoff_hz']):
                    raise RuntimeError('Native Butterworth filter differs from stage configuration')
            if operator in (BROAD_OPERATOR, GAUSSIAN_LOWPASS, LEGACY_BROAD_OPERATOR):
                info=baseline.backend_stats.get('time_filter') or {}
                smooth = operator != LEGACY_BROAD_OPERATOR
                boundary = 'FS' if kind == 'free_surface' or cross else 'AB'
                if (info.get('kind') != operator or info.get('boundary') != boundary
                        or info.get('self_adjoint') is not smooth):
                    raise RuntimeError('Wrong matched filter for '+kind)
                if operator == GAUSSIAN_LOWPASS and any(info.get(k) != current_filter[k] for k in ('pass_hz','stop_hz')):
                    raise RuntimeError('Incorrect stage corners for '+kind)
                if smooth:
                    sigma = 18.252 if boundary == 'FS' else 12.045
                    if info.get('sigma_hz') != sigma or (boundary == 'AB' and info.get('low_frequency_attenuation') != 0.899):
                        raise RuntimeError('Wrong Gaussian filter coefficients for '+kind)
            fullband_values.append([baseline.backend_stats['raw_objective'],baseline.backend_stats['raw_data_norm']])
            stage_report = dict(name=stage['name'], time_filter=current_filter,
                                objective=baseline.objective, data_norm=baseline.data_norm,
                                raw_objective=baseline.backend_stats['raw_objective'],
                                raw_data_norm=baseline.backend_stats['raw_data_norm'],
                                finite_difference={})
            if cross:
                reference = report['cases']['free_surface']['stages'][number]
                if not np.isclose(baseline.data_norm, reference['data_norm'], rtol=1e-12, atol=0.):
                    raise RuntimeError('FS and AB modeling must fit the identical filtered FS data')
            case_report['stages'].append(stage_report)
            for name, (dx,dz) in directions.items():
                analytic = float(np.sum(baseline.gradient_rx*dx)+np.sum(baseline.gradient_rz*dz))
                if not np.isfinite(analytic) or abs(analytic) < 1e-18:
                    raise RuntimeError(f'Degenerate filtered derivative: {kind}/{stage["name"]}/{name}')
                epsilon = .003
                plus = evaluate(mx+epsilon*dx,mz+epsilon*dz,name+'_plus').objective
                minus = evaluate(mx-epsilon*dx,mz-epsilon*dz,name+'_minus').objective
                finite_difference = (plus-minus)/(2*epsilon)
                error = abs(finite_difference-analytic)/max(abs(finite_difference),abs(analytic),1e-30)
                stage_report['finite_difference'][name] = dict(
                    epsilon=epsilon,finite_difference=finite_difference,adjoint=analytic,relative_error=error)
                save(output/'checks.json', report)
                if not np.isfinite(error) or error > 1e-5:
                    raise RuntimeError(f'Filtered gradient failed: {kind}/{stage["name"]}/{name}: {error}')
            print(f'[tiny multiscale] {kind} {stage["name"]} gradient passed', flush=True)
        common = np.asarray(fullband_values)
        fullband_error = float(np.max(np.abs(common-common[-1])/np.maximum(np.abs(common[-1]),1e-30)))
        case_report['raw_metrics_stage_invariance_relative_error'] = fullband_error
        if fullband_error > 1e-12:
            raise RuntimeError('Raw/fullband metrics changed between filter stages')
        for relative, digest in frozen.items():
            if _sha(folder/relative) != digest:
                raise RuntimeError('Static tiny case changed during stage evaluations: '+relative)
        case_report['static_case_unchanged'] = True
        case_report['passed'] = True
        save(output/'checks.json', report)
    report['passed'] = True
    save(output/'checks.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec-json', type=Path, required=True)
    args = parser.parse_args()
    require_hpc()
    source = json.loads(args.spec_json.read_text())
    spec = source.get('multiscale', source)
    validate_filters(args.output, spec)


if __name__ == '__main__':
    main()
