import math
import numpy as np

def normalized_dot(dot, norm_a, norm_b):
    if norm_a == 0 or norm_b == 0:
        return None
    value = dot / (norm_a * norm_b)
    if not math.isfinite(value) or not -1-1e-12 <= value <= 1+1e-12:
        raise ValueError('Invalid NCC')
    return float(np.clip(value, -1., 1.))


def physical_domain(x, z, surface, active, supplied=None):
    if supplied is not None:
        if supplied.shape != active.shape or np.any(supplied & ~active):
            raise ValueError('Invalid physical diagnostic domain')
        return supplied
    return (active & (x[None, :] >= 0) & (x[None, :] <= 25005)
            & (z[:, None] >= 0) & (z[:, None] <= 9990)
            & (z[:, None] > surface[None, :]))
