"""Self-contained three-uplift Vp/Rx/Rz experiment; no ancestor imports."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import correlate1d
from fwii2024.fd import D1_COEFFS
from fwii2024.model import ricker
from fwii2024.types import Grid, Shot
from fwii2024.free_surface import build_three_sided_sponge_model, build_four_sided_cpml_model
from fwii2024.topography import ImmersedTopography, build_parametric_immersed_topography
from checkpoint_solver import CheckpointSolver
from objective import TimeWeightedL2, validate_weighting

ROOT = Path(__file__).resolve().parent
CASES = {"flat": "Planar free surface", "sine": "Sinusoidal free surface",
         "absorbing": "Top CPML (no pressure-release surface)"}
EQUATION = "p_tt = Vp^2*Laplacian(p) + Vp*grad(Vp).grad(p) - 2*Vp^2*(Rx*p_x + Rz*p_z) + S"
DEFINITION = "Z=rho*Vp; Rx=D4_x(Z)/(2*Z); Rz=D4_z(Z)/(2*Z)"


def cells(length, spacing):
    n = round(length / spacing)
    if abs(n * spacing - length) > 1e-8:
        raise ValueError(f"{length} m is not on the {spacing} m grid")
    return n


def normalize_aperture(value):
    if value == "full":
        return "full"
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError("Aperture must be full or a positive maximum absolute offset in m")
    return number


def aperture_tag(value):
    value = normalize_aperture(value)
    return "full" if value == "full" else f"offset_{value:g}m".replace(".", "p")


def receiver_mask(c, aperture, source_x):
    rx = np.arange(cells(c["xmax_m"], c["receiver_spacing_m"])+1)*c["receiver_spacing_m"]
    aperture = normalize_aperture(aperture)
    offsets = np.abs(rx[None, :] - np.asarray(source_x)[:, None])
    mask = np.ones(offsets.shape, dtype=bool) if aperture == "full" else offsets <= aperture + 1.e-9
    if not np.all(mask.any(axis=1)):
        raise ValueError("At least one receiver is required at every shot")
    return mask


def validate(c):
    validate_weighting(c["time_weighting"], c["time_weight_reference_s"])
    positive = ["xmax_m", "zmax_m", "dx_m", "dz_m", "dt_s", "record_time_s", "fpeak_hz",
                "upper_vp_mps", "lower_vp_mps", "upper_density_kgm3", "lower_density_kgm3",
                "receiver_spacing_m", "parameter_scale", "interface_width_m", "source_nodal_scale",
                "sine_wavelength_m", "sponge_thickness_m"]
    if any(not np.isfinite(c[k]) or c[k] <= 0 for k in positive):
        raise ValueError("Nonpositive/nonfinite physical parameter")
    for k in ("iterations", "checkpoint_block_steps", "lbfgs_memory", "line_search_trials"):
        if int(c[k]) != c[k] or c[k] <= 0:
            raise ValueError(f"{k} must be a positive integer")
    if c["shot_counts"] != [2]:
        raise ValueError("This package has exactly two fixed shots")
    sources = np.asarray(c["source_x_m"], dtype=float)
    if sources.shape != (2,) or not np.isfinite(sources).all() or not 0 < sources[0] < sources[1] < c["xmax_m"]:
        raise ValueError("Require two distinct, ordered source_x_m positions inside the model")
    for sx in sources:
        cells(sx, c["dx_m"])
    apertures = [normalize_aperture(a) for a in c["apertures"]]
    if not apertures or len(set(apertures)) != len(apertures):
        raise ValueError("Require distinct nonempty apertures")
    for aperture in apertures:
        receiver_mask(c, aperture, sources)
    if not set(c["boundary_cases"]) <= set(CASES) or not c["boundary_cases"]:
        raise ValueError("Invalid boundary cases")
    if not 0 < c["interface_top_m"] < c["interface_base_m"] < c["zmax_m"]:
        raise ValueError("Interface outside model")
    if c["surface_mean_depth_m"] <= c["sine_amplitude_m"] or c["sine_amplitude_m"] < 0:
        raise ValueError("Invalid free surface")
    deepest_surface = c["surface_mean_depth_m"] + c["sine_amplitude_m"]
    if not deepest_surface < min(c["source_depth_m"], c["receiver_depth_m"]):
        raise ValueError("Fixed acquisition must be below both surfaces")
    if not max(c["source_depth_m"], c["receiver_depth_m"]) < c["update_min_depth_m"] < c["interface_top_m"] - 2*c["dz_m"]:
        raise ValueError("Update region must include all interface derivative stencils")
    centers = np.asarray(c["interface_centers_m"])
    if len(centers) != 3 or np.any(np.diff(centers) <= c["interface_width_m"]):
        raise ValueError("Require three separate, ordered uplifts")
    if centers[0] <= c["interface_width_m"]/2 or centers[-1] + c["interface_width_m"]/2 >= c["xmax_m"]:
        raise ValueError("Uplifts outside model")
    cells(c["xmax_m"], c["dx_m"]); cells(c["zmax_m"], c["dz_m"])
    cells(c["receiver_spacing_m"], c["dx_m"]); cells(c["xmax_m"], c["receiver_spacing_m"])
    cells(c["source_depth_m"], c["dz_m"]); cells(c["receiver_depth_m"], c["dz_m"])
    cells(c["record_time_s"], c["dt_s"])
    cfl = max(c["upper_vp_mps"], c["lower_vp_mps"]) * c["dt_s"] * np.hypot(1/c["dx_m"], 1/c["dz_m"])
    if cfl > c["ibm_cfl_limit"]:
        raise ValueError(f"CFL {cfl} exceeds configured limit")
    ppw = min(c["upper_vp_mps"], c["lower_vp_mps"]) / (c["fpeak_hz"] * max(c["dx_m"], c["dz_m"]))
    if ppw < 15 - 1e-10:
        raise ValueError("Require >=15 grid intervals per dominant wavelength; refine grid before increasing fpeak")
    return {"cfl": cfl, "dominant_wavelength_upper_m": c["upper_vp_mps"]/c["fpeak_hz"],
            "points_per_dominant_wavelength_min": ppw,
            "lambda_topo_over_lambda_upper": c["sine_wavelength_m"]*c["fpeak_hz"]/c["upper_vp_mps"],
            "amplitude_over_lambda_upper": c["sine_amplitude_m"]*c["fpeak_hz"]/c["upper_vp_mps"]}


def load_config(path=None):
    c = json.loads(Path(path or ROOT/"config.json").read_text(encoding="utf-8"))
    validate(c)
    return c


def fingerprint(c, case, nshots, backend="native", threads=1, aperture="full"):
    digest = hashlib.sha256(json.dumps([c, case, nshots, EQUATION, DEFINITION, backend, threads,
                                       normalize_aperture(aperture)], sort_keys=True).encode())
    for file in sorted(list(ROOT.glob("*.py")) + list((ROOT/"fwii2024").glob("*.py")) + list((ROOT/"native").glob("*.cpp"))):
        digest.update(str(file.relative_to(ROOT)).encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def physical_fields(c):
    x = np.arange(cells(c["xmax_m"], c["dx_m"]) + 1) * c["dx_m"]
    z = np.arange(cells(c["zmax_m"], c["dz_m"]) + 1) * c["dz_m"]
    interface = np.full_like(x, c["interface_base_m"])
    for center in c["interface_centers_m"]:
        interface[np.abs(x-center) <= c["interface_width_m"]/2] = c["interface_top_m"]
    lower = z[:, None] >= interface[None, :]
    vp = np.where(lower, c["lower_vp_mps"], c["upper_vp_mps"])
    rho = np.where(lower, c["lower_density_kgm3"], c["upper_density_kgm3"])
    return x, z, vp, rho, interface


def source_positions(c, nshots):
    if nshots != 2:
        raise ValueError("Require exactly two independent shots")
    requested = np.asarray(c["source_x_m"], dtype=float)
    actual = np.rint(requested/c["dx_m"]).astype(int)*c["dx_m"]
    return requested, actual


def make_geometry(c, grid, x, case):
    base = c["surface_mean_depth_m"]
    if case == "absorbing":
        n = grid.nx*grid.nz
        identity = sp.eye(n, format="csr")
        zero = sp.csr_matrix((n, n))
        return ImmersedTopography(np.full(grid.nx, base), np.ones((grid.nz, grid.nx), bool),
                                 np.zeros((grid.nz, grid.nx), bool), identity, identity,
                                 zero, zero, zero, zero, x.copy(), grid.z.copy(), ibm_order=4)
    amplitude = c["sine_amplitude_m"] if case == "sine" else 0.
    k = 2*np.pi/c["sine_wavelength_m"]
    def surface(values):
        return base-amplitude*np.cos(k*(np.asarray(values)-c["sine_center_m"]))
    def first(values):
        return amplitude*k*np.sin(k*(np.asarray(values)-c["sine_center_m"]))
    def second(values):
        return amplitude*k*k*np.cos(k*(np.asarray(values)-c["sine_center_m"]))
    return build_parametric_immersed_topography(grid, x, surface, first, second,
             ghost_band_cells=2, support_radius_initial_cells=2.5, support_radius_max_cells=8.,
             support_radius_grow=1.15, eta_cutoff_cells=0.5)


class Problem:
    def __init__(self, c, case, nshots, backend="native", threads=1, aperture="full"):
        validate(c)
        if backend not in ("native", "python") or not isinstance(threads, int) or threads < 1:
            raise ValueError("Invalid execution backend or thread count")
        if backend == "python" and threads != 1:
            raise ValueError("The reference Python backend uses one thread")
        self.backend, self.threads = backend, threads
        if case not in CASES or nshots != 2:
            raise ValueError("Invalid experiment selection")
        self.config, self.case, self.nshots = c, case, nshots
        self.aperture = normalize_aperture(aperture)
        self.x, self.z, self.vp, self.rho, self.interface = physical_fields(c)
        sponge_x = cells(c["sponge_thickness_m"], c["dx_m"])
        sponge_z = cells(c["sponge_thickness_m"], c["dz_m"])
        if sponge_x != sponge_z or c["dx_m"] != c["dz_m"]:
            raise ValueError("This portable implementation uses equal x/z grid spacing")
        self.pad = sponge_x + cells(c["padding_guard_m"], c["dx_m"])
        self.grid = Grid(len(self.x)+2*self.pad, len(self.z)+self.pad,
                         cells(c["record_time_s"], c["dt_s"])+1, c["dx_m"], c["dz_m"], c["dt_s"], 4)
        g = self.grid
        self.objective = TimeWeightedL2(g.t, c["time_weighting"], c["time_weight_reference_s"])
        xp = (np.arange(g.nx)-self.pad)*g.dx
        self.geometry = make_geometry(c, g, xp, case)
        self.ps = np.s_[:len(self.z), self.pad:self.pad+len(self.x)]
        ids = np.arange(self.vp.size).reshape(self.vp.shape)
        self.mapping = self.extend(ids).ravel()
        self.update = np.broadcast_to((self.z >= c["update_min_depth_m"])[:, None], self.vp.shape).copy()
        self.n = int(self.update.sum())
        self.scale, self.loss_scale = c["parameter_scale"], 1.
        velocity = self.extend(self.vp)
        model = build_three_sided_sponge_model(g, velocity, sponge_x, surface_iz=sponge_x-1,
                        pml_reflection=c["pml_reflection_target"], pml_power=c["pml_power"])
        if case == "absorbing":
            top = build_four_sided_cpml_model(g, velocity, sponge_x, c["surface_mean_depth_m"],
                       pml_reflection=c["pml_reflection_target"], pml_power=c["pml_power"]).cpml
            top_cells = cells(c["surface_mean_depth_m"], g.dz)
            az, bz, kz = top.a_z.copy(), top.b_z.copy(), top.kappa_z.copy()
            az[top_cells:] = 0.; bz[top_cells:] = 1.; kz[top_cells:] = 1.
            model = replace(model, cpml=replace(top, a_x=np.zeros_like(top.a_x), b_x=np.ones_like(top.b_x),
                          kappa_x=np.ones_like(top.kappa_x), a_z=az, b_z=bz, kappa_z=kz))
        self.model = model  # gx=D4(Vp)/Vp already supplied by sponge builder; do NOT zero it.
        impedance = velocity*self.extend(self.rho)
        self.true_rx = correlate1d(impedance, D1_COEFFS[4], axis=1, mode="nearest")/(2*g.dx*impedance)
        self.true_rz = correlate1d(impedance, D1_COEFFS[4], axis=0, mode="nearest")/(2*g.dz*impedance)
        self.requested_source_x, self.source_x = source_positions(c, nshots)
        self.receiver_x = np.arange(cells(c["xmax_m"], c["receiver_spacing_m"])+1)*c["receiver_spacing_m"]
        self.used_receiver_mask = receiver_mask(c, self.aperture, self.source_x)
        self.rec = np.column_stack([np.full(len(self.receiver_x), cells(c["receiver_depth_m"], g.dz)),
                     np.rint(self.receiver_x/g.dx).astype(int)+self.pad]).astype(int)
        wavelet = ricker(g.t, c["fpeak_hz"], c["source_delay_s"])
        self.shots = [Shot(cells(c["source_depth_m"], g.dz), int(round(sx/g.dx))+self.pad,
                           wavelet, c["source_nodal_scale"]) for sx in self.source_x]
        self.shot = self.shots[0]
        assert np.all(self.geometry.active[self.rec[:, 0], self.rec[:, 1]])
        assert all(self.geometry.active[s.iz, s.ix] for s in self.shots)
        for true_r in (self.true_rx, self.true_rz):
            assert np.array_equal(self.extend(true_r[self.ps]), true_r)
            assert np.max(abs(true_r[self.ps][~self.update])) == 0
        if backend == "native":
            from native_backend import NativeSolver
            self.solver = NativeSolver(self, c["checkpoint_block_steps"], threads)
        else:
            self.solver = CheckpointSolver(self, c["checkpoint_block_steps"])
        self.observed = None

    def extend(self, a):
        return np.pad(a, ((0, self.pad), (self.pad, self.pad)), mode="edge")

    def active_mask_for_shot(self, shot):
        # Match grid coordinates; Shot contains a NumPy wavelet and cannot be compared by ==.
        index = next(i for i, item in enumerate(self.shots)
                     if (item.iz, item.ix) == (shot.iz, shot.ix))
        return self.used_receiver_mask[index]

    def unpack(self, params):
        if params.shape != (2*self.n,):
            raise ValueError("Wrong optimization vector size")
        fields = []
        for values in (params[:self.n], params[self.n:]):
            physical = np.zeros_like(self.vp)
            physical[self.update] = self.scale*values
            fields.append(physical.ravel()[self.mapping].reshape(self.model.velocity.shape))
        return fields

    def forward(self, params=None, truth=False, nt=None):
        rx, rz = (self.true_rx, self.true_rz) if truth else self.unpack(params)
        matrix = self.solver.matrix(rx, rz)
        records = []
        for shot in self.shots:
            self.solver.set_shot(shot)
            records.append(self.solver.forward(matrix, nt)[0])
        return np.stack(records)

    def evaluate(self, params, nt=None):
        rx, rz = self.unpack(params)
        total = 0.
        folded_x = np.zeros(self.vp.size)
        folded_z = np.zeros(self.vp.size)
        records = []
        # Independent shots, sequential checkpoint/replay: memory does not scale with shot count.
        for index, shot in enumerate(self.shots):
            self.solver.set_shot(shot)
            loss, gradients, data = self.solver.evaluate(rx, rz, self.observed[index], self.loss_scale, nt)
            total += loss
            for dest, gradient in zip((folded_x, folded_z), gradients):
                dest += np.bincount(self.mapping, weights=gradient, minlength=self.vp.size)
            records.append(data)
        grad = self.scale*np.concatenate([a.reshape(self.vp.shape)[self.update] for a in (folded_x, folded_z)])
        if not np.isfinite(grad).all() or not np.isfinite(total):
            raise FloatingPointError("Nonfinite total objective or gradient")
        return float(total), grad, np.stack(records)

    def loss(self, data):
        residual = (data-self.observed[:, :data.shape[1]]) * self.used_receiver_mask[:, None, :]
        return self.objective.loss(residual, self.grid.dt, self.loss_scale)

    def metadata(self):
        return dict(configuration=self.config, case=self.case, nshots=self.nshots, equation=EQUATION,
                    aperture=self.aperture, aperture_tag=aperture_tag(self.aperture),
                    aperture_definition="maximum absolute horizontal source-receiver offset",
                    used_receiver_counts=self.used_receiver_mask.sum(axis=1).tolist(),
                    used_receiver_x_m=[self.receiver_x[mask].tolist() for mask in self.used_receiver_mask],
                    execution=dict(backend=self.backend, threads=self.threads, mpi=False,
                                   experiments="sequential", shots="sequential", precision="float64"),
                    reflectivity_definition=DEFINITION, source_x_requested_m=self.requested_source_x.tolist(),
                    source_x_actual_m=self.source_x.tolist(), source_z_m=self.config["source_depth_m"],
                    receiver_x_m=self.receiver_x.tolist(), receiver_z_m=self.config["receiver_depth_m"],
                    physical_shape_nz_nx=list(self.vp.shape), computational_shape_nz_nx=[self.grid.nz, self.grid.nx],
                    nt=self.grid.nt, numerical_design=validate(self.config),
                    inversion="Exact Vp fixed; independent Rx/Rz initialized to zero; no density update",
                    data="Raw full-record data on 201-node grid; per-shot receiver aperture mask; sqrt(t/reference_s) weighted residual; no time mute/AGC/trace balancing/regularization",
                    objective=self.objective.metadata(),
                    boundary="Sides/bottom: sponge + guard; top: IBM pressure release OR CPML",
                    limitations="Legacy sharp-interface expanded-impedance discretization is not physically amplitude validated; numerical consistency is not amplitude validation.")
