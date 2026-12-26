import hashlib
import json

def case_nshots(folder):
    values=[line.split('=',1)[1].strip() for line in (folder/'case.meta').read_text().splitlines()
            if line.startswith('nshots=')]
    if len(values)!=1 or int(values[0])<1: raise ValueError('Missing/invalid exported shot count')
    return int(values[0])


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def case_digest(folder):
    """Bind validation to the operator, every exported observation and update mask."""
    paths = sorted(p for p in (folder / 'static').rglob('*') if p.is_file())
    if not paths:
        raise ValueError('Missing static operator files')
    paths += [folder / name for name in
              ('case.meta', 'inversion_config.json', 'inversion_setup.npz')]
    config = json.loads((folder/'inversion_config.json').read_text())
    if config.get('initial_reflectivity') == 'gardner':
        paths += [folder/'initial_reflectivity.npz', folder/'initial_reflectivity.json']
    paths += [folder / 'observed' / f'shot_{shot:04d}.f64' for shot in range(case_nshots(folder))]
    marker = folder / 'legacy_boundary.txt'
    if marker.exists():
        paths.append(marker)
    entries = [(str(p.relative_to(folder)), sha(p)) for p in paths]
    return hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest()
