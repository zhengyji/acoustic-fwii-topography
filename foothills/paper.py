"""Portable entry points for the Canadian Foothills experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from topopml5.acquisition import acquisition_spec
from topopml5.invert import attach_observed, case_runner, production_preflight, plot_models
from topopml5.multiscale_invert import invert_multiscale
from topopml5.multiscale_spec import matched_broad_spec, short48_spec, fixed48_spec
from topopml5.prepare_suite import control
from topopml5.run_preview import prepare_canadian
from topopml5.validate_adjoint import save
from topopml5.validate_multiscale import validate_filters

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "data/canadian_foothills_15m/canadian_foothills_15m_fields.npz"
# Name -> acquisition, Gaussian sigma in cells, data objective. Spectra use forward data only.
EXPERIMENTS = {
    "spectra": ("three_short", 0, None),
    "five-exact": ("five_full", 0, matched_broad_spec),
    "five-smoothed": ("five_full", 15, matched_broad_spec),
    "full-exact": ("fortyeight_full", 0, matched_broad_spec),
    "full-smoothed": ("fortyeight_full", 15, matched_broad_spec),
    "short-direct": ("fortyeight_short", 15, fixed48_spec),
    "short-multiscale": ("fortyeight_short", 15, short48_spec),
}


def configuration(name, boundary, ranks=1, threads=2):
    profile, sigma, schedule = EXPERIMENTS[name]
    geometry = acquisition_spec(profile)
    if not 1 <= ranks <= geometry["nshots"] or threads < 1:
        raise ValueError("Use 1..nshots ranks and at least one thread per rank")
    spec = schedule() if schedule else None
    original_tolerance = name == "five-smoothed"
    return dict(boundary={"FS": "free_surface", "AB": "terrain_pml"}[boundary],
                acquisition_profile=profile, nshots=geometry["nshots"],
                source_x_m=geometry["source_x_m"], receiver_counts=geometry["receiver_counts"],
                max_abs_offset_m=geometry["max_abs_offset_m"], fpeak_hz=15.0,
                source_vertical_burial_m=7.5, receiver_vertical_burial_m=7.5,
                sigma_grid=sigma, smoothing_sigma_m=15*sigma,
                background="exact" if not sigma else "Gaussian sigma=15 cells",
                initial_reflectivity="zero", bathy_m=30., fixed_nonupdated_reflectivity=0.,
                checkpoint_interval=192, derivative_float_bytes=8,
                mpi_ranks=ranks, omp_threads=threads, model_scale=.01, maxcor=6,
                maxls=12 if original_tolerance else 40, gtol=1e-8 if original_tolerance else 0.,
                ftol=1e-12 if original_tolerance else 0., regularization="none",
                multiscale=spec, maxiter=spec["total_maxiter"] if spec else 0)


def verify_grid():
    if not MODEL.is_file():
        raise FileNotFoundError("Prepare the velocity grid first. See MODEL.md.")
    digest = hashlib.sha256()
    with np.load(MODEL, allow_pickle=False) as data:
        for field in ("x_m", "z_m", "vp_true_mps", "rho_kgm3", "surface_depth_m",
                      "active_mask", "first_subsurface_iz"):
            digest.update(data[field].tobytes())
    if digest.hexdigest() != "6fa87bf8ad192df731776ac505da08144b679278ab0f31bf50cabeba8e4549e4":
        raise ValueError("The prepared fields differ from the reference grid. Check MODEL.md.")


def prepare(folder, cfg):
    opts = dict(fpeak=cfg["fpeak_hz"], derivative_dtype=np.float64,
                profile=cfg["acquisition_profile"], source_gridpoint=1, receiver_gridpoint=1,
                snapshots=False, inversion_sigma_grid=cfg["sigma_grid"])
    if cfg["boundary"] == "free_surface":
        info = control(folder, "free_surface", **opts)
    else:
        info = prepare_canadian(folder, velocity_gradient_terms=True, **opts)
    if info["receiver_counts"] != cfg["receiver_counts"] or info["source_x_m"] != cfg["source_x_m"]:
        raise ValueError("Exported and requested acquisitions differ")
    if info["source_delay_s"] != .175 or "data_weight_mode=none" not in (folder/"case.meta").read_text().splitlines():
        raise ValueError("Unexpected source timing or data weights")
    with np.load(folder / "geometry.npz") as geo:
        x, z, h = geo["x"], geo["z"], geo["surface"]
        active = np.fromfile(folder/"static/active.u8", np.uint8).reshape(len(z), len(x)).astype(bool)
        mask = (active & (x[None, :] >= 0) & (x[None, :] <= 25005)
                & (z[:, None] >= 0) & (z[:, None] <= 9990)
                & (z[:, None] >= h[None, :] + cfg["bathy_m"] - 1e-12))
        np.savez_compressed(folder/"inversion_setup.npz", update_mask=mask, x=x, z=z, surface=h)
    cfg["update_cells"] = int(mask.sum())
    save(folder/"inversion_config.json", cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "check"])
    parser.add_argument("--boundary", choices=["FS", "AB"], default="FS")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, help="New directory for this experiment")
    parser.add_argument("--run", action="store_true", help="Without this flag only print the settings")
    args = parser.parse_args()
    check = args.experiment == "check"
    cfg = configuration(args.experiment, args.boundary, args.ranks, args.threads) if not check else None
    folder = (args.output or (ROOT / "results" / (args.experiment + "-" + args.boundary))).resolve()
    if not args.run:
        print(json.dumps(cfg if cfg else short48_spec(), indent=2))
        return
    if folder.exists():
        raise FileExistsError(f"Choose an unused --output directory: {folder}")
    backend = ROOT/"build/canadian5_normal_cpml"
    if not backend.is_file():
        raise FileNotFoundError("Compile the native backend with make first.")
    if check:
        validate_filters(folder, short48_spec(), executable=backend)
        return
    if args.ranks > 1 and (ROOT/"build/mode").read_text().strip() != "mpi":
        raise RuntimeError("Run make mpi before using more than one rank")
    verify_grid()
    if cfg["multiscale"]:
        validate_filters(folder / "validation", cfg["multiscale"], executable=backend)
    case = folder/"case"
    folder.mkdir(exist_ok=True, parents=True)
    prepare(case, cfg)
    driver = case_runner(case)
    driver._run(["--mode", "generate-observed"], log_path=case/"forward.log")
    attach_observed(case, case)
    if cfg["multiscale"]:
        production_preflight(case)
        invert_multiscale(case, cfg, driver, plot_models)


if __name__ == "__main__":
    main()
