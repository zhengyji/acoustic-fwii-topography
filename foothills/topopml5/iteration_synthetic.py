"""Lossless middle-shot snapshots for accepted iterations, never line-search trials."""
import json
from pathlib import Path
import tempfile

import numpy as np

from topopml5.acquisition import shot_receiver_coordinates
from topopml5.inversion_guard import sha
from topopml5.validate_adjoint import save


def save_iteration_synthetic(folder, runner, iteration, checkpoint, *, shot_index=None):
    """Recompute exactly the accepted checkpoint using its fixed inversion medium.

    The existing single-shot runner uses one MPI rank with the configured OpenMP
    threads on the same host. No forward/adjoint kernel changes.
    Only the NPZ and its lightweight index survive; temporary backend files do not.
    """
    folder, checkpoint = Path(folder), Path(checkpoint)
    if iteration < 1 or isinstance(iteration, bool):
        raise ValueError('Synthetic snapshots require a positive accepted iteration')
    if shot_index is None:
        if runner.nshots < 1 or runner.nshots % 2 != 1:
            raise ValueError('A unique middle shot requires an odd shot count; select shot_index explicitly for even counts')
        shot_index = runner.nshots // 2
    if type(shot_index) is not int or not 0 <= shot_index < runner.nshots:
        raise ValueError('Invalid saved shot index')
    shot = shot_index
    nrec = int(runner.receiver_counts()[shot])
    dt = float(runner.meta['dt'])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid synthetic sample interval')
    target = folder/'synthetic_iterations'
    target.mkdir(exist_ok=True)
    destination = target/f'iter_{iteration:03d}.npz'
    index_path = target/'manifest.json'
    index = (json.loads(index_path.read_text()) if index_path.exists() else
             dict(policy='accepted iterations only; no iteration zero or line-search trials',
                  shot_number=shot+1, shot_index=shot, dtype='float64',
                  layout='time,receiver', shape=[runner.nt,nrec], dt_s=dt,
                  processing='none; lossless compression; no clipping, normalization, mute, AGC or filtering',
                  transport='Arrays remain local to the run directory',
                  entries=[]))
    entries = index['entries']
    if (index['shot_index'] != shot or index['shape'] != [runner.nt,nrec]
            or index['dt_s'] != dt
            or [e['iteration'] for e in entries] != list(range(1,iteration))
            or destination.exists()):
        raise RuntimeError('Synthetic iteration sequence mismatch or existing snapshot; refusing overwrite')
    checkpoint_hash = sha(checkpoint)
    with np.load(checkpoint) as model:
        if int(model['iteration']) != iteration:
            raise ValueError('Checkpoint iteration does not match synthetic iteration')
        rx, rz = model['rx'], model['rz']
        objective = float(model['objective'])
        normalized_objective = float(model['normalized_objective'])
    for values in (rx,rz):
        if values.dtype != np.float64 or values.shape != runner.shape or not np.isfinite(values).all():
            raise ValueError('Invalid accepted reflectivity checkpoint')
    if not np.isfinite([objective,normalized_objective]).all():
        raise ValueError('Invalid accepted objective')
    with np.load(folder/'geometry.npz') as geo:
        coords = dict(**shot_receiver_coordinates(geo, shot, nrec),
                      source_x=geo['source_x'][shot], source_z=geo['source_z'][shot])
    if (coords['receiver_x'].shape != (nrec,) or coords['receiver_z'].shape != (nrec,)
            or not all(np.isfinite(value).all() for value in coords.values())):
        raise ValueError('Invalid middle-shot geometry')
    relative_model = str(checkpoint.relative_to(folder))
    # This uniquely owned temporary directory is cleaned on success or failure.
    with tempfile.TemporaryDirectory(prefix=f'.iter_{iteration:03d}_',dir=target) as temporary:
        staging = Path(temporary)
        data = runner.forward_shot(shot,rx,rz,work_dir=staging,log_path=folder/'synthetic_forward.log')
        if data.dtype != np.float64 or data.shape != (runner.nt,nrec) or not np.isfinite(data).all():
            raise ValueError('Invalid middle-shot synthetic output')
        if sha(checkpoint) != checkpoint_hash:
            raise RuntimeError('Accepted checkpoint changed during synthetic forward calculation')
        pending = staging/'snapshot.npz'
        np.savez_compressed(pending,d_syn=data,t=np.arange(runner.nt)*dt,**coords,
                            iteration=iteration,shot_number=shot+1,shot_index=shot,dt=dt,
                            objective=objective,normalized_objective=normalized_objective,
                            model_checkpoint=relative_model,model_sha256=checkpoint_hash,
                            coordinate_unit='m',time_unit='s',
                            processing=index['processing'])
        digest, size = sha(pending), pending.stat().st_size
        pending.replace(destination)
    entry = dict(iteration=iteration,file=str(destination.relative_to(folder)),
                 sha256=digest,bytes=size,model_checkpoint=relative_model,
                 model_sha256=checkpoint_hash,objective=objective,
                 normalized_objective=normalized_objective)
    entries.append(entry)
    save(index_path,index)
    return entry
