"""Matched spectra and zero-phase continuation for the paper experiments."""
from copy import deepcopy

LEGACY_BROAD_OPERATOR = 'shot3_broad_shape_v1'
BROAD_OPERATOR = 'fs_ab_gaussian_smooth_v1'


def matched_broad_spec(revision=BROAD_OPERATOR):
    if revision == BROAD_OPERATOR:
        return dict(
            revision=revision, source_fpeak_hz=15.,
            filter_type='Stationary zero-phase Gaussian FS low-pass and smooth AB low-frequency attenuation',
            stages=[dict(name='matched_broad', maxiter=50, time_filter=dict(operator=revision))],
            total_maxiter=50, strict_accepted_iterations=True,
            data_objective='0.5 * dt * ||A (obs-syn)||^2 / (dt * ||A obs||^2), summed over the survey before division',
            filter_policy='FS: exp(-0.5*(f/18.252)^2). AB: 1-0.899*exp(-0.5*(f/12.045)^2). Frequency in Hz. Same operator on every trace of one boundary, zero extension and crop to the original record.',
            fullband_reference='Unfiltered J/J0 is retained alongside the smooth-filtered objective.',
        )
    if revision != LEGACY_BROAD_OPERATOR:
        raise ValueError('Unknown matched filter revision')
    return dict(revision=revision, source_fpeak_hz=15., filter_type='frozen FS/AB early-late broadband shaping',
                stages=[dict(name='matched_broad', maxiter=50, time_filter=dict(operator=revision))],
                total_maxiter=50, strict_accepted_iterations=True,
                data_objective='0.5 * dt * ||A (obs-syn)||^2 / (dt * ||A obs||^2), summed over the survey before division',
                filter_policy='Frozen shot-3 design; boundary-specific early/late shapers, 5/10/30/40 Hz envelope; horizontal-offset cosine crossfade; no mute, AGC or trace scaling.',
                fullband_reference='Unfiltered J/J0 is retained alongside the matched-band objective.')


GAUSSIAN_LOWPASS = 'fs_ab_gaussian_lowpass_v1'
SHORT48_REVISION = 'fortyeight_gaussian_raised_cosine_v1'
FIXED48_REVISION = 'fortyeight_fixed_matched_broad_30_v1'


BUTTER48_REVISION = 'fortyeight_1020m_butterworth3_5x8'
BUTTER_OPERATOR = 'butterworth3_lowpass'
TAPER48_REVISION = 'fortyeight_510m_pure_cosine_3_6_10_15_raw_5x10_v1'


def check_common_taper(info, corners):
    if (not isinstance(info, dict) or info.get('kind') != 'zero_padded_raised_cosine_lowpass'
            or info.get('self_adjoint') is not True or 'boundary' in info
            or any(info.get(k) != corners[k] for k in ('pass_hz', 'stop_hz'))):
        raise RuntimeError('Native pure cosine filter differs from stage configuration')


def fixed48_spec():
    base = matched_broad_spec()
    return dict(base, revision=FIXED48_REVISION, total_maxiter=30,
                stages=[dict(base['stages'][0], maxiter=30)])


def short48_spec():
    base = matched_broad_spec()
    bands = [(5., 8.), (8., 12.), (12., 18.), (18., 26.)]
    stages = [dict(name=f'lp{int(stop)}', maxiter=10, time_filter=dict(
        operator=GAUSSIAN_LOWPASS, pass_hz=start, stop_hz=stop)) for start, stop in bands]
    stages.append(dict(name='matched_broad', maxiter=10, time_filter=dict(operator=BROAD_OPERATOR)))
    return dict(base, revision=SHORT48_REVISION, stages=stages,
                filter_type='Zero-phase boundary-specific Gaussian shaping times a common raised-cosine low-pass',
                filter_policy=base['filter_policy'] + ' Multiply by the stage response on the same FFT grid; crop once. Final stage retains only Gaussian shaping. No mute or AGC.')



def validate_multiscale(spec):
    choices = (matched_broad_spec(), fixed48_spec(), short48_spec())
    if spec not in choices:
        raise ValueError("This release supports the three frequency schedules used in the paper.")
    return deepcopy(spec)
