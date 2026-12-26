"""Fixed time-weighted least squares, shared by line search and adjoint replay.

J = dt/2 * sum((W * (d_syn - d_obs))**2).
The adjoint residual is W.T @ W @ (d_syn - d_obs), not W @ residual.
Forward data remain raw; all shots/receivers use the same diagonal W.
"""
import numpy as np


def validate_weighting(kind, reference_s):
    if kind not in ("sqrt_t", "none"):
        raise ValueError("time_weighting must be 'sqrt_t' or 'none'")
    if not np.isfinite(reference_s) or reference_s <= 0:
        raise ValueError("time_weight_reference_s must be finite and positive")


class TimeWeightedL2:
    def __init__(self, t_s, kind="sqrt_t", reference_s=1.):
        validate_weighting(kind, reference_s)
        t_s = np.asarray(t_s, dtype=float)
        if t_s.ndim != 1 or t_s.size == 0 or not np.isfinite(t_s).all() or np.any(t_s < 0):
            raise ValueError("Require a nonempty, finite, nonnegative recording-time vector")
        self.kind, self.reference_s = kind, float(reference_s)
        self.weights = np.sqrt(t_s / reference_s) if kind == "sqrt_t" else np.ones_like(t_s)
        self.weights_squared = self.weights**2
        self.weights.setflags(write=False)
        self.weights_squared.setflags(write=False)

    def _time_slice(self, residual):
        if residual.ndim not in (2, 3) or not 0 < residual.shape[-2] <= len(self.weights):
            raise ValueError("Expected residual [time, receiver] or [shot, time, receiver]")
        return slice(0, residual.shape[-2])

    def apply(self, residual):
        """Weighted residual for objective/plots; never modify the supplied data."""
        return residual * self.weights[self._time_slice(residual), None]

    def loss(self, residual, dt_s, loss_scale=1.):
        if not np.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("Require a finite positive objective normalization")
        return float(.5 * dt_s * np.sum(self.apply(residual)**2) / loss_scale)

    def adjoint_residual(self, residual, loss_scale=1.):
        """d(J/J0)/d(data), excluding dt (applied at receiver injection)."""
        if not np.isfinite(loss_scale) or loss_scale <= 0:
            raise ValueError("Require a finite positive objective normalization")
        return residual * self.weights_squared[self._time_slice(residual), None] / loss_scale

    def metadata(self):
        return dict(type="time_weighted_L2", time_weighting=self.kind,
                    residual_weight="sqrt(t / reference_s)" if self.kind == "sqrt_t" else "1",
                    time_weight_reference_s=self.reference_s, time_origin="recording t=0, no source-delay shift",
                    objective="0.5*dt*sum((W*(d_syn-d_obs))**2)",
                    adjoint_data_source="dt*W.T*W*(d_syn-d_obs)/J0",
                    normalization="one fixed weighted J0 from the zero-Rx/Rz model per experiment",
                    weights_identical_across_shots_receivers_and_boundaries=True,
                    stored_observed_and_synthetic="raw, unweighted")
