"""Shared acquisition specification; metadata-only functions use stdlib only."""
import math

CASES = ('terrain_pml', 'free_surface')
REVISION = 'five_interior_shots_one_spacing_v2'
TWO_FULL_REVISION = 'two_interior_shots_full_offset_v1'
THREE_SHORT_REVISION = 'three_quarter_shots_one_spacing_first_underground_v1'
SIXTY_SHORT_REVISION = 'sixty_interior_shots_one_spacing_first_underground_v1'
SIXTY_OFFSET300_REVISION = 'sixty_interior_shots_offset300_first_underground_v1'
SIXTY_FULL_REVISION = 'sixty_interior_shots_full_offset_first_underground_v1'
HORIZONTAL_REVISION = 'middle_shot_horizontal_source_receivers_z2010_v1'
HORIZONTAL_Z_M = 2010.
PROFILES = ('five_short', 'five_full', 'two_full', 'middle_horizontal', 'three_short', 'sixty_short', 'sixty_offset300', 'sixty_full', 'sixty_offset105', 'fortyeight_short', 'fortyeight_1020', 'fortyeight_full')
FREQUENCIES_HZ = (10., 12., 15.)


def source_spec(fpeak=10.):
    """Change only the Ricker frequency; keep delay, peak and PML coefficients fixed."""
    fpeak = float(fpeak)
    if fpeak not in FREQUENCIES_HZ:
        raise ValueError('This frequency sensitivity experiment supports 10, 12 or 15 Hz.')
    return dict(fpeak_hz=fpeak, source_delay_s=.175,
                source_normalization='Unit peak per shot; no equal-energy normalization',
                pml_reference_frequency_hz=10., cpml_alpha_max_per_s=math.pi*10,
                frequency_comparison='Only source frequency changes; acquisition, medium and PML parameters fixed')


def acquisition_spec(profile='five_short'):
    nx, dx = 1668, 15.
    length = (nx-1)*dx
    if profile in ('fortyeight_short', 'fortyeight_1020'):
        # Align shot 25 with archived full-aperture shot 31 for an exact pressure preview.
        center, stride = 847, 34
        indices = [center + (i - 24) * stride for i in range(48)]
        sources = [i * dx for i in indices]
        spacing = stride * dx
        wide = profile == 'fortyeight_1020'
        radius = 2 * stride if wide else stride
        ranges = [[max(0, i-radius), min(nx, i+radius+1)] for i in indices]
        return dict(acquisition_revision='fortyeight_1020m_two_spacings_v1' if wide else 'fortyeight_510m_one_spacing_v1',
                    physical_length_m=length, nshots=len(indices), source_local_ix=indices,
                    source_fractions=[x/length for x in sources], nominal_source_x_m=sources,
                    source_x_m=sources, nominal_shot_spacing_m=spacing,
                    actual_shot_spacings_m=[spacing]*(len(indices)-1), max_abs_offset_m=radius*dx,
                    actual_max_abs_offset_m=[max(i-lo, hi-1-i)*dx for i,(lo,hi) in zip(indices,ranges)],
                    receiver_spacing_m=dx, receiver_index_ranges=ranges, receiver_count=None,
                    receiver_counts=[hi-lo for lo,hi in ranges],
                    receiver_window=('Both sides to two shot spacings; clip at the physical line ends' if wide else
                                     'Both sides to one shot spacing; clip at the physical line ends'),
                    grid_rounding='Exact 34-cell spacing; shot 25 at x=12705 m')
    if profile in ('five_full', 'sixty_full', 'fortyeight_full'):
        # Preserve the matching short survey's source coordinates exactly.
        short, revision = {
            'five_full': ('five_short', 'five_sixth_shots_full_offset_first_underground_v1'),
            'sixty_full': ('sixty_short', SIXTY_FULL_REVISION),
            'fortyeight_full': ('fortyeight_short', 'fortyeight_510m_full_offset_v1'),
        }[profile]
        spec = acquisition_spec(short)
        nshots = spec['nshots']
        spec.update(acquisition_revision=revision,
                    max_abs_offset_m=None,
                    actual_max_abs_offset_m=[max(x,length-x) for x in spec['source_x_m']],
                    receiver_index_ranges=[[0,nx] for _ in range(nshots)],
                    receiver_counts=[nx]*nshots, receiver_count=nx,
                    receiver_window='Full physical receiver line, both endpoints included; no offset truncation')
        if profile != 'fortyeight_full':
            spec['grid_rounding'] = 'Sources: nearest 15 m grid point, ties to even; retain all physical receivers'
        return spec
    if profile == 'sixty_offset300':
        # Keep all sixty source positions; only reduce the horizontal receiver aperture.
        spec = acquisition_spec('sixty_short')
        half_width = 20  # Exactly 300 m on the unchanged 15 m receiver grid.
        ranges = [[ix-half_width, ix+half_width+1] for ix in spec['source_local_ix']]
        spec.update(acquisition_revision=SIXTY_OFFSET300_REVISION,
                    max_abs_offset_m=300., actual_max_abs_offset_m=[300.]*60,
                    receiver_index_ranges=ranges, receiver_counts=[41]*60, receiver_count=41,
                    receiver_window='Both sides of each actual source, abs(x_receiver-x_source) <= 300 m',
                    grid_rounding='Sources: nearest 15 m grid point, ties to even; receiver offset limit exactly 300 m')
        return spec
    if profile == 'middle_horizontal':
        # Keep exactly the former third shot's x coordinates and offset window.
        spec = acquisition_spec('five_short')
        for key in ('source_fractions', 'nominal_source_x_m', 'source_x_m',
                    'source_local_ix', 'receiver_index_ranges', 'receiver_counts'):
            spec[key] = spec[key][2:3]
        spec.update(acquisition_revision=HORIZONTAL_REVISION, nshots=1,
                    actual_shot_spacings_m=[], original_five_shot_number=3,
                    source_receiver_absolute_z_m=HORIZONTAL_Z_M,
                    depth_reference='Absolute physical z from model top; NOT burial below terrain',
                    actual_max_abs_offset_m=[4155.],
                    receiver_window='Original middle-shot window, 555 receivers, x=8355..16665 m',
                    geometry='One source and all its receivers on the same horizontal line')
        return spec
    if profile == 'two_full':
        nominal = [length/3., 2.*length/3.]
        indices = [round(x/dx) for x in nominal]
        source_x = [ix*dx for ix in indices]
        return dict(acquisition_revision=TWO_FULL_REVISION,physical_length_m=length,nshots=2,
                    source_fractions=[1/3,2/3],nominal_source_x_m=nominal,source_x_m=source_x,
                    source_local_ix=indices,nominal_shot_spacing_m=length/3.,
                    actual_shot_spacings_m=[source_x[1]-source_x[0]],
                    max_abs_offset_m=None,actual_max_abs_offset_m=[max(x,length-x) for x in source_x],
                    receiver_spacing_m=dx,receiver_index_ranges=[[0,nx],[0,nx]],
                    receiver_counts=[nx,nx],receiver_count=nx,
                    receiver_window='Full physical receiver line, including both endpoints; no offset truncation',
                    grid_rounding='Nearest 15 m grid point, ties to even; all physical receiver grid points retained')
    if profile not in ('five_short', 'three_short', 'sixty_short', 'sixty_offset105'):
        raise ValueError('Unknown acquisition profile: '+str(profile))
    divisor = {'three_short':4, 'five_short':6, 'sixty_short':61, 'sixty_offset105':61}[profile]
    spacing = length/divisor
    nominal = [k*spacing for k in range(1,divisor)]
    indices = [round(x/dx) for x in nominal]  # nearest grid, ties to even
    source_x = [ix*dx for ix in indices]
    offset_factor = 1.05 if profile == 'sixty_offset105' else 1.
    limit = offset_factor * spacing
    half_width = math.floor(limit/dx)
    ranges = [[max(0,ix-half_width),min(nx,ix+half_width+1)] for ix in indices]
    counts = [stop-start for start,stop in ranges]
    revision = {4:THREE_SHORT_REVISION, 6:REVISION, 61:SIXTY_SHORT_REVISION}[divisor]
    result = dict(acquisition_revision=revision,
                physical_length_m=length,nshots=divisor-1,
                source_fractions=[k/divisor for k in range(1,divisor)],
                nominal_source_x_m=nominal,source_x_m=source_x,
                source_local_ix=indices,nominal_shot_spacing_m=spacing,
                actual_shot_spacings_m=[b-a for a,b in zip(source_x[:-1],source_x[1:])],
                max_abs_offset_m=limit,receiver_spacing_m=dx,
                receiver_index_ranges=ranges,receiver_counts=counts,
                receiver_count=counts[0],
                receiver_window=f'Both sides of each actual source, abs(x_receiver-x_source) <= L/{divisor}',
                grid_rounding=f'Nearest 15 m grid point, ties to even; common offset limit is nominal L/{divisor}')
    if divisor in (4,61):
        result['actual_max_abs_offset_m']=[
            max(abs(start*dx-sx),abs((stop-1)*dx-sx))
            for sx,(start,stop) in zip(source_x,ranges)]
    if offset_factor != 1.:
        result.update(acquisition_revision='sixty_interior_shots_105pct_spacing_v1',
                      offset_spacing_factor=offset_factor, receiver_count=None,
                      receiver_window='Physical receivers on both sides within 1.05 nominal shot spacings',
                      grid_rounding='Round sources to nearest grid point; keep receivers within the nominal horizontal limit and physical endpoints')
    return result


def receiver_coordinates(x, z, receiver_lists):
    """Store shot rows with trailing NaNs only for missing geometry entries at the line ends."""
    import numpy as np
    counts = np.array([len(rec) for rec in receiver_lists], dtype=np.int64)
    shape = (len(counts), max(counts))
    rx, rz = np.full(shape, np.nan), np.full(shape, np.nan)
    for i, rec in enumerate(receiver_lists):
        rx[i, :counts[i]] = x[rec[:, 1]]
        rz[i, :counts[i]] = z[rec[:, 0]]
    fields = dict(receiver_x=rx, receiver_z=rz)
    if counts.min() != counts.max():
        fields['receiver_counts'] = counts
    return fields


def shot_receiver_coordinates(geometry, shot, count):
    """Return just the recorded coordinates, including for older fixed-width surveys."""
    if 'receiver_counts' in geometry and int(geometry['receiver_counts'][shot]) != count:
        raise ValueError('Geometry and data receiver counts differ')
    coordinates = {}
    for key in ('receiver_x', 'receiver_z'):
        array = geometry[key]
        row = array[shot] if array.ndim == 2 else array
        if 'receiver_counts' in geometry:
            row = row[:count]
        if row.shape != (count,):
            raise ValueError('Unexpected receiver coordinate shape')
        coordinates[key] = row
    return coordinates


def source_grid_index(first_subsurface_iz, source_gridpoint=2, top_pad=0):
    """One-based underground grid point; receiver indices are independent."""
    if source_gridpoint not in (1, 2) or isinstance(source_gridpoint, bool):
        raise ValueError('Source must be at underground grid point 1 or 2')
    return int(first_subsurface_iz) + source_gridpoint - 1 + top_pad


def build_acquisition(grid, first_subsurface_iz, top_pad=0, left_pad=60, fpeak=10., profile='five_short',
                      source_gridpoint=2, receiver_gridpoint=2):
    # This function is called only during model preparation on an HPC node.
    import numpy as np
    from fwii2024.types import Shot
    from fwii2024.model import ricker
    spec = acquisition_spec(profile)
    first = np.asarray(first_subsurface_iz,dtype=np.int64)
    if first.shape!=(1668,):
        raise ValueError('Expected physical first-subsurface indices of length 1668')
    source_grid_index(0, receiver_gridpoint)  # Same one-based underground convention.
    if profile == 'middle_horizontal':
        physical_iz = int(round(HORIZONTAL_Z_M/15.))
        start, stop = spec['receiver_index_ranges'][0]
        if not 0 <= physical_iz < 667 or np.any(physical_iz < first[start:stop]):
            raise ValueError('Horizontal source/receiver line must be inside the physical underground domain')
        receivers = np.column_stack([np.full(1668, physical_iz+top_pad),
                                     np.arange(1668)+left_pad])
    else:
        receivers = np.column_stack([first+receiver_gridpoint-1+top_pad,np.arange(1668)+left_pad])
    source = source_spec(fpeak)
    wavelet = ricker(grid.t,source['fpeak_hz'],source['source_delay_s'])
    wavelet /= abs(wavelet).max()
    shots = [Shot(iz=int(receivers[ix,0]) if profile=='middle_horizontal'
                  else source_grid_index(first[ix],source_gridpoint,top_pad),
                  ix=int(receivers[ix,1]),wavelet=wavelet.copy())
             for ix in spec['source_local_ix']]
    lists = [receivers[start:stop].copy() for start,stop in spec['receiver_index_ranges']]
    return shots, lists, spec
