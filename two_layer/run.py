#!/usr/bin/env python3
"""Linux C++ two-shot, full/500/250 m aperture suite. No inversion unless --run."""
import os
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
from experiment import (ROOT, CASES, Problem, load_config, fingerprint, validate, source_positions,
                        normalize_aperture, aperture_tag, receiver_mask)
from plotting import model_preview, truth_plot, reconstruction, gathers, loss_curve
from objective import TimeWeightedL2


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def atomic_npz(path, **values):
    path = Path(path)
    temp = path.with_name(path.name+".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    os.replace(temp, path)


def write_history(directory, history, loss_scale):
    temp = directory/"history.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    os.replace(temp, directory/"history.csv")
    # Accepted updates only, including iteration 0. Full float64 precision, no rounding.
    temp = directory/"convergence.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["iteration", "J", "J0", "J_over_J0", "elapsed_s"])
        writer.writeheader()
        for row in history:
            writer.writerow(dict(iteration=row["iteration"], J=row["objective_ratio"]*loss_scale,
                                 J0=loss_scale, J_over_J0=row["objective_ratio"], elapsed_s=row["elapsed_s"]))
    os.replace(temp, directory/"convergence.csv")


def append_trial(directory, row):
    path = directory/"line_search.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def direction_lbfgs(gradient, memory):
    q, alphas = gradient.copy(), []
    for s, y, inv_sy in reversed(memory):
        alpha = inv_sy*float(s@q)
        alphas.append(alpha)
        q -= alpha*y
    gamma = 1. if not memory else float(memory[-1][0]@memory[-1][1])/float(memory[-1][1]@memory[-1][1])
    result = gamma*q
    for (s, y, inv_sy), alpha in zip(memory, reversed(alphas)):
        result += s*(alpha-inv_sy*float(y@result))
    result = -result
    if not np.isfinite(result).all() or gradient@result >= 0:
        memory.clear()
        result = -gradient
    return result


def save_state(directory, signature, params, gradient, loss, scale, memory, history):
    shape = (0, len(params))
    atomic_npz(directory/"restart.npz", fingerprint=signature, params=params, gradient=gradient,
               objective_ratio=loss, loss_scale=scale,
               memory_s=np.stack([a[0] for a in memory]) if memory else np.empty(shape),
               memory_y=np.stack([a[1] for a in memory]) if memory else np.empty(shape),
               memory_inv_sy=np.array([a[2] for a in memory]), history_json=json.dumps(history))


def save_result(directory, p, params, iteration, loss, data, history):
    # Persist numeric curves before plotting, so a figure failure cannot lose accepted values.
    write_history(directory, history, p.loss_scale)
    rx, rz = [a[p.ps] for a in p.unpack(params)]
    atomic_npz(directory/f"iteration_{iteration:03d}.npz", rx=rx, rz=rz, synthetic=data,
               objective_ratio=loss, iteration=iteration, fixed_vp_file="model.npz",
               time_weights_file="time_weights.npz", synthetic_is_raw=True,
               observed_file="observed.npz", t_s=p.grid.t, source_x_m=p.source_x, receiver_x_m=p.receiver_x,
               used_receiver_mask=p.used_receiver_mask, aperture=aperture_tag(p.aperture))
    reconstruction(p, rx, rz, iteration, loss, directory/f"iteration_{iteration:03d}.png")
    gathers(p, p.observed, data, directory/f"data_fit_{iteration:03d}.png")
    gathers(p, p.observed, data, directory/f"data_fit_weighted_{iteration:03d}.png", weighted=True)
    loss_curve(history, directory/"objective_history.png")


def initialize_data(p, directory, signature):
    atomic_npz(directory/"time_weights.npz", t_s=p.grid.t, w=p.objective.weights,
               w_squared=p.objective.weights_squared, fingerprint=signature,
               objective_json=json.dumps(p.objective.metadata()))
    path = directory/"observed.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["fingerprint"]) != signature:
                raise ValueError("Observed data/configuration fingerprint mismatch")
            p.observed = saved["data"].copy()
            assert np.array_equal(saved["source_x_m"], p.source_x)
            assert np.array_equal(saved["receiver_x_m"], p.receiver_x)
            assert np.array_equal(saved["t_s"], p.grid.t)
            assert np.array_equal(saved["used_receiver_mask"], p.used_receiver_mask)
        if p.observed.shape != (p.nshots, p.grid.nt, len(p.rec)) or not np.isfinite(p.observed).all():
            raise ValueError("Invalid observed cache")
    else:
        print("Generating independent observed shots, complete record", flush=True)
        p.observed = p.forward(truth=True)
        atomic_npz(path, fingerprint=signature, data=p.observed, t_s=p.grid.t,
                   source_x_m=p.source_x, source_z_m=p.config["source_depth_m"],
                   receiver_x_m=p.receiver_x, receiver_z_m=p.config["receiver_depth_m"],
                   used_receiver_mask=p.used_receiver_mask, aperture=aperture_tag(p.aperture))
    atomic_npz(directory/"model.npz", vp_mps=p.vp, density_kgm3=p.rho,
               true_rx=p.true_rx[p.ps], true_rz=p.true_rz[p.ps], update_mask=p.update,
               x_m=p.x, z_m=p.z, interface_depth_m=p.interface, surface_z_m=p.geometry.surface_depth[p.pad:p.pad+len(p.x)])
    truth_plot(p, directory)


def run_case(config, case, nshots, output, resume=False, target=None, backend="native", threads=1, aperture="full"):
    """target is an internal smoke-test override only; CLI runs config['iterations']."""
    aperture = normalize_aperture(aperture)
    directory = Path(output)/aperture_tag(aperture)/case
    directory.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(config, case, nshots, backend, threads, aperture)
    meta_path = directory/"metadata.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if not resume:
            raise FileExistsError(f"Existing experiment: {directory}. Use --resume, or a new --output.")
        if old["fingerprint"] != signature:
            raise ValueError(f"Configuration or source code changed; use a NEW output directory: {directory}")
    elif any(directory.iterdir()):
        raise FileExistsError(f"Unrecognized nonempty output directory: {directory}")
    lock = directory/"RUNNING.lock"
    try:
        fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Lock exists: {lock}. Confirm no process is using this case before removing only this lock.")
    os.close(fd)
    start = time.monotonic()
    target = config["iterations"] if target is None else target
    p = None
    meta = dict(fingerprint=signature, status="preparing", case=case, nshots=nshots, aperture=aperture,
                requested_iterations=target, completed_iterations=0,
                started_utc=datetime.now(timezone.utc).isoformat(), configuration=config)
    if meta_path.exists():
        meta.update(old)
        meta.update(requested_iterations=target, status="preparing")
    atomic_json(meta_path, meta)
    try:
        p = Problem(config, case, nshots, backend, threads, aperture)
        meta.update(p.metadata())
        print(f"{nshots} shots / {aperture_tag(aperture)} / {case}: constructing/checking exact operator", flush=True)
        errors = []
        for shot in p.shots:
            p.solver.set_shot(shot)
            errors.append(p.solver.check_step(p.true_rx, p.true_rz))
        meta["one_step_original_operator_relative_errors"] = errors
        initialize_data(p, directory, signature)
        checkpoint = directory/"restart.npz"
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as s:
                if str(s["fingerprint"]) != signature:
                    raise ValueError("Restart fingerprint mismatch")
                params, gradient = s["params"].copy(), s["gradient"].copy()
                loss, p.loss_scale = float(s["objective_ratio"]), float(s["loss_scale"])
                memory = [(a.copy(), b.copy(), float(r)) for a, b, r in zip(s["memory_s"], s["memory_y"], s["memory_inv_sy"])]
                history = json.loads(str(s["history_json"]))
            last = history[-1]["iteration"]
            print(f"Resuming accepted iteration {last}; preserving L-BFGS history", flush=True)
            # Repair a figure/output interrupted after the atomic restart commit.
            required = [directory/f"iteration_{last:03d}.{ext}" for ext in ("npz", "png")]
            required.append(directory/f"data_fit_{last:03d}.png")
            required.append(directory/f"data_fit_weighted_{last:03d}.png")
            if not all(file.exists() for file in required):
                data = p.forward(params)
                save_result(directory, p, params, last, loss, data, history)
            write_history(directory, history, p.loss_scale)
            loss_curve(history, directory/"objective_history.png")
        else:
            params = np.zeros(2*p.n)
            initial_weighted_loss, gradient, data = p.evaluate(params)
            if not np.isfinite(initial_weighted_loss) or initial_weighted_loss <= 0:
                raise RuntimeError("Zero or invalid initial objective; no meaningful inversion")
            p.loss_scale = initial_weighted_loss
            loss, gradient = 1., gradient/initial_weighted_loss
            memory = []
            history = [dict(iteration=0, objective_ratio=loss, elapsed_s=time.monotonic()-start,
                            rx_max_abs=0., rz_max_abs=0.)]
            save_state(directory, signature, params, gradient, loss, p.loss_scale, memory, history)
            save_result(directory, p, params, 0, loss, data, history)
            last = 0
        meta.update(status="running", initial_unnormalized_weighted_objective=p.loss_scale, completed_iterations=last)
        atomic_json(meta_path, meta)
        base_elapsed = history[-1]["elapsed_s"]
        start = time.monotonic()
        for iteration in range(last+1, target+1):
            if not np.any(gradient):
                raise RuntimeError(f"Zero gradient at {last}; cannot claim {target} accepted updates")
            direction = direction_lbfgs(gradient, memory)
            slope = float(gradient@direction)
            alpha = min(1., config["max_trial_increment_inv_m"]/(p.scale*max(float(np.max(abs(direction))), 1e-30)))
            accepted = False
            for trial in range(config["line_search_trials"]):
                candidate = params+alpha*direction
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        trial_data = p.forward(candidate)
                        trial_loss = p.loss(trial_data)
                except FloatingPointError:
                    trial_loss = float("inf")
                accepted = bool(np.isfinite(trial_loss) and trial_loss < loss and
                                trial_loss <= loss+config["armijo_c1"]*alpha*slope)
                append_trial(directory, dict(iteration=iteration, trial=trial+1, alpha=alpha,
                                             objective_ratio=trial_loss, accepted=accepted))
                print(f"{nshots}/{case}: iteration {iteration}, trial {trial+1}, J/J0={trial_loss:.8g}, accepted={accepted}", flush=True)
                if accepted:
                    break
                alpha *= .5
            if not accepted:
                raise RuntimeError(f"Line search failed at iteration {iteration}; previous accepted state preserved")
            new_loss, new_gradient, data = p.evaluate(candidate)
            if abs(new_loss-trial_loss) > 1e-10*max(abs(trial_loss), 1.):
                raise RuntimeError("Forward / checkpoint-replay loss disagreement")
            s, y = candidate-params, new_gradient-gradient
            sy = float(s@y)
            if sy > 1e-12*np.linalg.norm(s)*np.linalg.norm(y):
                memory.append((s.copy(), y.copy(), 1./sy))
                memory = memory[-config["lbfgs_memory"]:]
            params, gradient, loss = candidate, new_gradient, new_loss
            rx, rz = [a[p.ps] for a in p.unpack(params)]
            history.append(dict(iteration=iteration, objective_ratio=loss,
                                elapsed_s=base_elapsed+time.monotonic()-start,
                                rx_max_abs=float(np.max(abs(rx))), rz_max_abs=float(np.max(abs(rz)))))
            # Commit accepted mathematical state first. Resume repairs missing plots/data.
            save_state(directory, signature, params, gradient, loss, p.loss_scale, memory, history)
            save_result(directory, p, params, iteration, loss, data, history)
            meta.update(completed_iterations=iteration, objective_ratio=loss)
            atomic_json(meta_path, meta)
        meta.update(status="complete", completed_iterations=history[-1]["iteration"], objective_ratio=loss,
                    elapsed_s=history[-1]["elapsed_s"], finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(meta_path, meta)
        print(f"FINISHED {nshots}/{case}: {meta['completed_iterations']} accepted iterations", flush=True)
        return meta
    except BaseException as error:
        meta.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    error=f"{type(error).__name__}: {error}")
        atomic_json(meta_path, meta)
        raise
    finally:
        lock.unlink(missing_ok=True)


def plan(c, shots, cases, backend="native", threads=1, apertures=None):
    apertures = c["apertures"] if apertures is None else apertures
    return dict(experiments=[dict(nshots=n, aperture=normalize_aperture(a), aperture_tag=aperture_tag(a),
                case=b, iterations=c["iterations"], source_x_actual_m=source_positions(c, n)[1].tolist(),
                used_receiver_counts=receiver_mask(c, a, source_positions(c, n)[1]).sum(axis=1).tolist())
                for n in shots for a in apertures for b in cases],
                numerical_design=validate(c), record_time_s=c["record_time_s"], dt_s=c["dt_s"],
                receiver_count=round(c["xmax_m"]/c["receiver_spacing_m"])+1,
                objective=TimeWeightedL2(np.array([0., c["record_time_s"]]), c["time_weighting"],
                                        c["time_weight_reference_s"]).metadata(),
                execution=dict(backend=backend, threads=threads, mpi=False,
                               experiments="sequential", shots="sequential"),
                scope="Plan only: no forward modeling or inversion has been run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true", help="Run selected production cases")
    mode.add_argument("--preview", action="store_true", help="Only draw geometry/model; no wave propagation")
    mode.add_argument("--smoke", action="store_true", help="Short numerical checks and tiny fixture inversion, NOT production")
    parser.add_argument("--config", type=Path, default=ROOT/"config.json")
    parser.add_argument("--output", type=Path, default=ROOT/"results_2shot")
    parser.add_argument("--shots", nargs="+", type=int, choices=[2])
    parser.add_argument("--apertures", nargs="+", help="Maximum absolute offset in m: full 500 250")
    parser.add_argument("--cases", nargs="+", choices=list(CASES))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--backend", choices=["native", "python"], default="native")
    parser.add_argument("--threads", type=int, default=1,
                        help="Native threads (default 1); >1 requires --openmp build")
    args = parser.parse_args()
    if args.threads < 1 or (args.backend == "python" and args.threads != 1):
        parser.error("Use positive --threads; Python reference requires --threads 1")
    c = load_config(args.config)
    shots = list(dict.fromkeys(args.shots or c["shot_counts"]))
    cases = list(dict.fromkeys(args.cases or c["boundary_cases"]))
    try:
        apertures = list(dict.fromkeys(normalize_aperture(a) for a in
                                       (args.apertures or c["apertures"])))
    except ValueError as error:
        parser.error(str(error))
    if args.smoke:
        from validate_native import main as smoke
        smoke(c, args.threads)
    elif args.preview:
        model_preview(c, ROOT/"preview")
        atomic_json(ROOT/"preview"/"experiment_plan.json", plan(c, shots, cases, args.backend, args.threads, apertures))
        print("Geometry-only preview:", ROOT/"preview", flush=True)
    elif args.run:
        if args.backend == "native":
            from native_backend import library
            lib = library()
            if args.threads > 1 and not lib.fwii_omp_enabled():
                parser.error("Rebuild with python build_native.py --openmp for multiple threads")
        for n in shots:
            for aperture in apertures:
                for case in cases:
                    try:
                        run_case(c, case, n, args.output, args.resume, backend=args.backend,
                                 threads=args.threads, aperture=aperture)
                    finally:
                        # Partial numeric curves also survive a failed/interrupted case.
                        try:
                            from compare_curves import export_comparisons
                            export_comparisons(args.output)
                        except Exception as error:
                            print(f"Curve comparison skipped: {error}. Per-case CSVs are preserved.", flush=True)
    else:
        print(json.dumps(plan(c, shots, cases, args.backend, args.threads, apertures), indent=2, ensure_ascii=False))
        print("Use --run for production; --smoke for a short installation test; --preview for geometry only.")


if __name__ == "__main__":
    main()
