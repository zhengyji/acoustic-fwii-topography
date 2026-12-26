import json
from pathlib import Path
import numpy as np
from topopml5.acquisition import acquisition_spec

def read_offset_bins(folder, evaluation, result):
    """Verify all 48 native energy tables and bin the actual source/receiver pairs."""
    survey = acquisition_spec('fortyeight_full')
    with np.load(folder/'geometry.npz') as geometry:
        sources = geometry['source_x']
        receivers = geometry['receiver_x']
    np.testing.assert_allclose(sources, survey['source_x_m'], atol=1e-8, rtol=0)
    line = np.arange(survey['receiver_count']) * survey['receiver_spacing_m']
    shape = (len(sources), len(line))
    if receivers.ndim == 1:
        receivers = np.broadcast_to(receivers, shape)
    np.testing.assert_allclose(receivers, np.broadcast_to(line, shape), atol=1e-8, rtol=0)
    files = [evaluation/f'trace_energy_{i:04d}.f64' for i in range(len(sources))]
    energies = np.empty((*shape, 2))
    for k, path in enumerate(files):
        values = np.fromfile(path, dtype=np.float64)
        if values.size != 2 * len(line) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'Invalid native trace energies in {path}')
        energies[k] = values.reshape(-1, 2)
    # Independent accumulation order from the C++ time-major objective.
    np.testing.assert_allclose(energies.sum(axis=(0, 1)), [2*result.objective, result.data_norm],
                               rtol=1e-8, atol=0, err_msg='Trace energies disagree with the filtered objective')
    offsets = np.abs(receivers - sources[:, None])
    width = survey['nominal_shot_spacing_m']
    # [0,510], (510,1020], ... . Both signs of offset contribute to each bin.
    edges = np.arange(1, int(np.ceil(offsets.max()/width))+1) * width
    index = np.searchsorted(edges, offsets.round(6), side='left').ravel()
    counts = np.bincount(index)
    sums = [np.bincount(index, weights=field.ravel()) for field in
            (offsets, energies[:, :, 0], energies[:, :, 1])]
    rows = []
    for k, (count, distance, residual, observed) in enumerate(zip(counts, *sums)):
        if not count:
            continue
        rows.append(dict(lower_m=k*width, upper_m=(k+1)*width, mean_offset_m=distance/count,
                         traces=count, residual_energy=residual, observed_energy=observed,
                         relative_l2=np.sqrt(residual/observed) if observed > 0 else None))
    for path in files:
        path.unlink()
    return rows


def relative_error(bins):
    observed = bins['observed_energy'].sum()
    return np.sqrt(bins['residual_energy'].sum()/observed) if observed > 0 else None
