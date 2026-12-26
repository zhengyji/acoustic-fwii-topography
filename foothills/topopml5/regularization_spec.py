"""Frozen, stdlib-only specification for an opt-in joint-sparsity pilot."""
import math


OBJECTIVE_FIELDS = ('regularization_penalty', 'regularization_objective',
                    'total_objective', 'normalized_total_objective')


def joint_sparse_spec(weight):
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError('Joint-sparse weight must be a finite positive number')
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError('Joint-sparse weight must be finite and positive')
    return dict(kind='joint_smooth_l1', revision='joint_sparse_hpf_v1',
                weight=float(weight), epsilon_1pm=1e-4, reflectivity_scale_1pm=1e-3,
                normalization='initial_data_objective_per_case', domain='update_mask',
                target='absolute_reflectivity', aggregation='mean_over_update_cells')


def validate_regularization(value):
    """Legacy/missing configuration is exactly the unregularized path."""
    if value is None or value == 'none':
        return None
    if not isinstance(value, dict):
        raise ValueError('Unknown regularization specification')
    expected = joint_sparse_spec(value.get('weight'))
    if value != expected:
        raise ValueError('Frozen joint-sparse specification mismatch')
    return expected
