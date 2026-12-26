"""Smoothed group-L1 penalty coupling physical Rx and Rz at each update cell.

P = mean((sqrt(Rx**2 + Rz**2 + epsilon**2) - epsilon) / s_R)
E = J_data + lambda * J_data(initial) * P.
J_data(initial) is fixed for the entire run, including all line-search trials.
No true reflectivity, component-wise rescaling, or data gain enters this term.
"""
import numpy as np

from topopml5.regularization_spec import validate_regularization


class JointSparse:
    def __init__(self, mask, spec, initial_data_objective):
        self.spec = validate_regularization(spec)
        if self.spec is None:
            raise ValueError('JointSparse requires an enabled specification')
        self.mask = np.asarray(mask, dtype=bool).copy()
        self.count = int(self.mask.sum())
        self.reference = float(initial_data_objective)
        if not self.count or not np.isfinite(self.reference) or self.reference <= 0:
            raise ValueError('JointSparse needs update cells and a positive initial data objective')
        self.factor = self.reference * self.spec['weight']

    def evaluate(self, rx, rz):
        """Return dimensionless P and physical gradients of lambda*J0*P on mask."""
        if rx.shape != self.mask.shape or rz.shape != self.mask.shape:
            raise ValueError('Reflectivity/update-mask shape mismatch')
        x, z = np.asarray(rx[self.mask], dtype=float), np.asarray(rz[self.mask], dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(z).all():
            raise ValueError('Nonfinite reflectivity in joint-sparse domain')
        epsilon, scale = self.spec['epsilon_1pm'], self.spec['reflectivity_scale_1pm']
        radius = np.hypot(np.hypot(x, z), epsilon)
        # Algebraically radius-epsilon; avoids cancellation close to zero.
        penalty = float(np.mean((x*(x/(radius+epsilon)) + z*(z/(radius+epsilon)))/scale))
        coefficient = self.factor/(self.count*scale)
        return penalty, coefficient*(x/radius), coefficient*(z/radius)

    def terms(self, data_objective, penalty):
        regularization = self.factor*penalty
        return dict(regularization_penalty=penalty, regularization_objective=regularization,
                    total_objective=float(data_objective)+regularization)
