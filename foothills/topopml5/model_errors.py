"""Model-space diagnostics only: never used by the optimizer or line search."""
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from topopml5.inversion_guard import sha
from topopml5.ncc_history import normalized_dot, physical_domain
from topopml5.validate_adjoint import save


COMPONENT_COLUMNS = (
    'rx_rel_l2_pct', 'rz_rel_l2_pct', 'joint_rel_l2_pct',
    'rx_rmse_1pm', 'rz_rmse_1pm',
)
ERROR_COLUMNS = COMPONENT_COLUMNS + tuple('update_'+k for k in COMPONENT_COLUMNS)


class ModelErrorRecorder:
    """Cache true reflectivity once; record iteration zero and accepted updates."""

    def __init__(self, folder, shape, *, include_ncc=False):
        self.folder = Path(folder)
        self.shape = tuple(shape)
        self.rows = []
        self.include_ncc = include_ncc
        self.columns = ERROR_COLUMNS + (tuple(prefix+component+'_ncc'
            for prefix in ('','update_') for component in ('rx','rz','joint')) if include_ncc else ())
        self.csv_path = self.folder/'model_error_history.csv'
        self.json_path = self.folder/'model_error_history.json'
        self.metadata_path = self.folder/'model_error_metadata.json'
        if any(p.exists() for p in (self.csv_path,self.json_path,self.metadata_path)):
            raise RuntimeError('Model-error output already exists; refusing overwrite/restart')
        with np.load(self.folder/'inversion_setup.npz') as setup:
            x, z, surface = setup['x'], setup['z'], setup['surface']
            update = setup['update_mask'].astype(bool)
            supplied_domain = setup['physical_mask'].astype(bool) if 'physical_mask' in setup else None
        if (self.shape != (len(z),len(x)) or update.shape != self.shape
                or surface.shape != x.shape
                or not all(np.isfinite(v).all() for v in (x,z,surface))):
            raise ValueError('Invalid model-error geometry or update mask')
        active = np.fromfile(self.folder/'static/active.u8',np.uint8).reshape(self.shape).astype(bool)
        physical = physical_domain(x,z,surface,active,supplied_domain)
        if not physical.any() or not update.any() or np.any(update & ~physical):
            raise ValueError('Empty model-error domain or update cells outside the physical underground domain')
        self.masks = {'physical':physical, 'update':update}
        truth = {}
        references = {}
        for component in ('rx','rz'):
            path = self.folder/'static'/f'true_{component}.f64'
            values = np.fromfile(path,np.float64).reshape(self.shape)
            if not np.isfinite(values[physical]).all():
                raise ValueError('Nonfinite true reflectivity in the evaluation domain')
            truth[component] = values
            references[component] = dict(file=str(path.relative_to(self.folder)),sha256=sha(path))
        self.truth = {}
        self.norms = {}
        domains = {}
        for domain, mask in self.masks.items():
            self.truth[domain] = {k:v[mask].copy() for k,v in truth.items()}
            self.norms[domain] = {k:float(np.linalg.norm(v)) for k,v in self.truth[domain].items()}
            if not np.isfinite(list(self.norms[domain].values())).all():
                raise ValueError('Nonfinite true reflectivity norm')
            domains[domain] = dict(
                cells=int(mask.sum()),
                mask_sha256=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
                true_discrete_l2_norm=self.norms[domain],
                description=('Physical subsurface specified in inversion_setup.npz' if domain=='physical' and supplied_domain is not None else
                             'Active underground physical grid only; x=0..25005 m, z=0..9990 m; '
                             'exclude air, extended padding and PML; include fixed shallow cells'
                             if domain=='physical' else
                             'Exact inversion_setup.npz update_mask; excludes the frozen shallow band'))
        save(self.metadata_path,dict(
            schema_version=1, shape_z_x=list(self.shape), domains=domains, references=references,
            geometry_and_update_mask=dict(file='inversion_setup.npz',
                                          sha256=sha(self.folder/'inversion_setup.npz')),
            reference_policy='Use this case true_rx/true_rz used to generate observations; never derive truth from smoothed Vp',
            boundary_note='Boundary-specific coefficient extension can affect shallow true reflectivity; references are identified per case',
            relative_l2_formula='100 * norm(R_est - R_true, 2) / norm(R_true, 2), over the specified domain',
            joint_formula='100 * hypot(norm(dx), norm(dz)) / hypot(norm(Rx_true), norm(Rz_true)); NOT mean of component percentages',
            rmse_formula='sqrt(sum((R_est-R_true)^2)/number_of_domain_cells)',
            percent_unit='%', rmse_unit='m^-1', weighting='Equal cell weights on the uniform grid',
            zero_reference_policy='Zero true norm: relative error is null in JSON / blank in CSV; absolute RMSE remains defined',
            samples='Iteration 0 plus every accepted L-BFGS iteration; no line-search trials',
            processing='Raw float64 arrays; no clipping, amplitude rescaling, shift alignment, smoothing or band matching',
            interpretation='0% is exact; a zero estimate of nonzero truth gives 100%; values may exceed 100% and need not decrease with the data objective',
            ncc_definition=('Uncentered zero-lag dot product divided by both norms; joint concatenates Rx/Rz; '
                            'zero norms yield null. Diagnostic only, never used for optimization.' if include_ncc else None),
            csv_columns=['iteration',*self.columns,'objective','normalized_objective','model_checkpoint']))

    def measure(self, rx, rz):
        fields = {'rx':np.asarray(rx),'rz':np.asarray(rz)}
        if any(v.shape != self.shape or v.dtype != np.float64 for v in fields.values()):
            raise ValueError('Expected full-domain float64 reflectivity arrays')
        result = {}
        for domain, mask in self.masks.items():
            errors = {}
            dots, estimate_norms = [], []
            prefix = '' if domain=='physical' else 'update_'
            for component, values in fields.items():
                estimate = values[mask]
                delta = estimate-self.truth[domain][component]
                if not np.isfinite(delta).all():
                    raise ValueError('Nonfinite reconstructed reflectivity in the evaluation domain')
                error = float(np.linalg.norm(delta))
                reference = self.norms[domain][component]
                errors[component] = error
                result[prefix+component+'_rel_l2_pct'] = 100.*(error/reference) if reference>0. else None
                result[prefix+component+'_rmse_1pm'] = error/math.sqrt(delta.size)
                if self.include_ncc:
                    dot = float(np.dot(estimate,self.truth[domain][component]))
                    norm = float(np.linalg.norm(estimate))
                    result[prefix+component+'_ncc'] = normalized_dot(dot,norm,reference)
                    dots.append(dot); estimate_norms.append(norm)
            denominator = math.hypot(*self.norms[domain].values())
            result[prefix+'joint_rel_l2_pct'] = (
                100.*(math.hypot(*errors.values())/denominator) if denominator>0. else None)
            if self.include_ncc:
                result[prefix+'joint_ncc'] = normalized_dot(sum(dots),math.hypot(*estimate_norms),denominator)
        if not all(v is None or math.isfinite(v) for v in result.values()):
            raise ValueError('Nonfinite model-error statistic')
        return result

    def record(self, iteration, rx, rz, objective, normalized_objective, checkpoint):
        if isinstance(iteration,bool) or iteration != len(self.rows):
            raise ValueError('Model errors require sequential iteration 0,1,2,...')
        if not np.isfinite([objective,normalized_objective]).all():
            raise ValueError('Nonfinite objective in model-error record')
        row = dict(iteration=iteration,**self.measure(rx,rz),objective=float(objective),
                   normalized_objective=float(normalized_objective),
                   model_checkpoint=str(Path(checkpoint).relative_to(self.folder)))
        rows = self.rows+[row]
        temporary = self.csv_path.with_suffix('.csv.tmp')
        with temporary.open('w',newline='',encoding='utf-8') as stream:
            writer = csv.DictWriter(stream,fieldnames=[
                'iteration',*self.columns,'objective','normalized_objective','model_checkpoint'])
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(self.csv_path)
        save(self.json_path,rows)
        self.rows.append(row)
        return row
