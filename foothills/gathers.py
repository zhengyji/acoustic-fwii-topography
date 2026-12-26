"""Export a filtered pressure gather and optional checkpoint prediction."""
import argparse
from pathlib import Path
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq
from topopml5.invert import case_runner
from topopml5.acquisition import shot_receiver_coordinates


def filtered(data, dt, fs):
    nt = data.shape[0]
    nfft = 1 << (2*nt - 1).bit_length()
    f = rfftfreq(nfft, dt)
    response = np.exp(-0.5*(f/18.252)**2) if fs else 1 - .899*np.exp(-0.5*(f/12.045)**2)
    result = np.empty_like(data)
    for start in range(0, data.shape[1], 24):
        group = slice(start, start + 24)
        result[:, group] = irfft(rfft(data[:, group], n=nfft, axis=0)*response[:, None],
                                 n=nfft, axis=0)[:nt]
    return result


def spectrum(data, dt):
    nt, nr = data.shape
    freq = rfftfreq(nt, dt)
    keep = freq <= 60.
    window = np.hanning(nt)[:, None]
    power = np.zeros_like(freq)
    for start in range(0, nr, 24):
        group = data[:, start:start+24]
        ft = rfft((group-group.mean(axis=0))*window, axis=0)
        power += (abs(ft)**2).sum(axis=1)
    return freq[keep], np.sqrt(power[keep]/nr), np.average(freq[keep], weights=power[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Experiment directory written by paper.py")
    parser.add_argument("--shot", type=int, required=True, help="One-based shot number")
    parser.add_argument("--iteration", type=int, help="Also predict a gather using this checkpoint")
    args = parser.parse_args()
    folder = args.output.resolve()/"case"
    driver = case_runner(folder)
    idx = args.shot - 1
    if not 0 <= idx < driver.nshots:
        parser.error("Shot outside the acquisition")
    data = driver.load_observed_shot(idx)
    dt = float(driver.meta["dt"])
    fs = (folder/"legacy_boundary.txt").is_file()
    obs = filtered(data, dt, fs)
    freq, before, mb = spectrum(data, dt)
    _, after, ma = spectrum(obs, dt)
    print(f"Power-weighted mean frequency (0-60 Hz): {mb:.2f} Hz before, {ma:.2f} Hz after")
    with np.load(folder/"geometry.npz") as geo:
        fields = dict(shot=args.shot, dt=dt, source_x=geo["source_x"][idx],
                      source_z=geo["source_z"][idx], t=np.arange(len(data))*dt,
                      **shot_receiver_coordinates(geo, idx, data.shape[1]),
                      raw_obs=data, d_obs=obs, freq_hz=freq, rms_before=before, rms_after=after)
    name = f"gather_{args.shot:03d}"
    if args.iteration is not None:
        name += f"_iter_{args.iteration:03d}"
        checkpoint = folder/"checkpoints"/f"checkpoint_iter_{args.iteration:03d}.npz"
        import tempfile
        with tempfile.TemporaryDirectory(dir=folder) as temp, np.load(checkpoint) as model:
            predicted = driver.forward_shot(idx, model["rx"], model["rz"],
                                              work_dir=Path(temp), log_path=folder/"prediction.log")
        syn = filtered(predicted, dt, fs)
        fields.update(iteration=args.iteration, d_syn=syn, residual=syn-obs)
    dest = folder/(name+".npz")
    with dest.open("xb") as stream:
        np.savez_compressed(stream, **fields)
    print(dest)


if __name__ == "__main__":
    main()
