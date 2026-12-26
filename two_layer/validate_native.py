"""Tiny two-shot aperture/adjoint/CSV checks. No production inversion."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
import csv
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile
import time
from unittest.mock import patch
import numpy as np
from experiment import (ROOT, CASES, Problem, load_config, source_positions,
                        receiver_mask, aperture_tag, fingerprint)
from checkpoint_solver import CheckpointSolver
from compare_curves import export_comparisons, collect_curves


def source_hashes():
    paths = [ROOT/name for name in ("experiment.py", "run.py", "native_backend.py",
             "checkpoint_solver.py", "objective.py", "plotting.py", "compare_curves.py", "native/kernel.cpp")]
    paths += sorted((ROOT/"fwii2024").glob("*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def tiny_config(c):
    return dict(c, xmax_m=400., zmax_m=350., interface_centers_m=[100., 200., 300.],
                interface_width_m=40., interface_top_m=130., interface_base_m=200.,
                surface_mean_depth_m=40., sine_amplitude_m=10., sine_wavelength_m=100.,
                sine_center_m=200., source_x_m=[150., 250.],
                source_depth_m=70., receiver_depth_m=80., receiver_spacing_m=10.,
                update_min_depth_m=100., sponge_thickness_m=50., padding_guard_m=50.,
                record_time_s=.28, source_delay_s=.06, iterations=2, checkpoint_block_steps=80)


def relative(a, b):
    return float(np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b), 1.e-30))


def check_csv(directory, c):
    with (directory/"convergence.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with np.load(directory/"observed.npz") as saved:
        observed, mask, times = saved["data"], saved["used_receiver_mask"], saved["t_s"]
    losses = []
    for row in rows:
        iteration = int(row["iteration"])
        with np.load(directory/f"iteration_{iteration:03d}.npz") as saved:
            residual = (saved["synthetic"]-observed)*mask[:, None, :]
            losses.append(.5*c["dt_s"]*np.sum(residual**2*times[None, :, None]))
    for row, loss in zip(rows, losses):
        np.testing.assert_allclose(float(row["J"]), loss, rtol=2.e-12)
        np.testing.assert_allclose(float(row["J0"]), losses[0], rtol=2.e-12)
        np.testing.assert_allclose(float(row["J_over_J0"]), loss/losses[0], rtol=2.e-12)
    assert float(rows[0]["J_over_J0"]) == 1.
    return rows


def main(config, threads=1):
    from run import run_case, plan, atomic_json
    start = time.perf_counter()
    report = dict(platform=platform.platform(), threads=threads,
                  scope="400 x 350 m, 0.28 s, 2-shot tiny fixtures; NO production modeling",
                  source_hashes=source_hashes(), checks=[], production_inversion_run=False)
    planned = plan(config, [2], list(CASES), threads=threads)
    assert len(planned["experiments"]) == 9
    assert all(row["iterations"] == 100 for row in planned["experiments"])
    np.testing.assert_array_equal(source_positions(config, 2)[1], [750., 1250.])
    expected = [("full", 201, [[0., 2000.], [0., 2000.]]),
                (500., 101, [[250., 1250.], [750., 1750.]]),
                (250., 51, [[500., 1000.], [1000., 1500.]])]
    rx = np.arange(201)*10.
    for aperture, count, intervals in expected:
        mask = receiver_mask(config, aperture, [750., 1250.])
        np.testing.assert_array_equal(mask.sum(axis=1), [count, count])
        assert [[rx[m][0], rx[m][-1]] for m in mask] == intervals
    report["production_plan"] = planned
    c = tiny_config(config)
    for case in CASES:
        # Reduced offset windows are used on the tiny grid to test truly excluded receivers.
        for aperture in ("full", 100., 50.):
            print(f"TINY {case}, 2 shots, aperture={aperture}, threads={threads}", flush=True)
            p = Problem(c, case, 2, threads=threads, aperture=aperture)
            native = p.solver
            reference = CheckpointSolver(p, c["checkpoint_block_steps"])
            p.solver = reference
            p.observed = p.forward(truth=True)
            observed = p.observed.copy()
            p.loss_scale = p.loss(p.forward(np.zeros(2*p.n)))
            params = np.random.default_rng(736).normal(size=2*p.n)*1.e-3
            ref_loss, ref_gradient, ref_data = p.evaluate(params)
            p.solver = native
            loss, gradient, data = p.evaluate(params)
            errors = dict(data=relative(data, ref_data), gradient=relative(gradient, ref_gradient))
            assert max(errors.values()) < 1.e-9
            np.testing.assert_allclose(loss, ref_loss, rtol=1.e-11)
            np.testing.assert_allclose(loss, p.loss(data), rtol=1.e-12)
            expected_loss = .5*p.grid.dt*np.sum(
                (data-observed)**2*p.used_receiver_mask[:, None, :]*p.grid.t[None, :, None])/p.loss_scale
            np.testing.assert_allclose(loss, expected_loss, rtol=1.e-12)
            direction = gradient/np.linalg.norm(gradient)
            epsilon = 1.e-4
            finite = (p.loss(p.forward(params+epsilon*direction)) -
                      p.loss(p.forward(params-epsilon*direction)))/(2*epsilon)
            exact = float(gradient@direction)
            fd_error = abs(finite-exact)/max(abs(finite), abs(exact), 1.e-20)
            assert fd_error < 2.e-5
            if aperture != "full":
                p.observed = observed + 123.*(~p.used_receiver_mask[:, None, :])
                ignored_loss, ignored_gradient, _ = p.evaluate(params)
                assert ignored_loss == loss and np.array_equal(gradient, ignored_gradient)
                assert p.loss(data) == p.objective.loss(
                    (data-observed)*p.used_receiver_mask[:, None, :], p.grid.dt, p.loss_scale)
                p.observed = observed
            native.set_shot(p.shots[0])
            step_error = native.check_step(p.true_rx, p.true_rz)
            assert fingerprint(c, case, 2, aperture=aperture) != fingerprint(c, case, 2, aperture=75.)
            report["checks"].append(dict(case=case, aperture=aperture, reference_relative_errors=errors,
                directional_derivative_relative_error=fd_error, original_operator_error=step_error,
                selected_receivers=p.used_receiver_mask.sum(axis=1).tolist(),
                outside_aperture_has_zero_loss_and_gradient_effect=aperture != "full"))
            del p, native, reference
            gc.collect()
    # End-to-end optimizer and exports use the requested aperture names on the tiny fixture.
    with tempfile.TemporaryDirectory(prefix="fwii_two_offsets_smoke_") as temp:
        output = Path(temp)
        for aperture in ("full", 500., 250.):
            if aperture == 250.:
                try:
                    with patch("run.reconstruction", side_effect=RuntimeError("test plot failure")):
                        run_case(c, "flat", 2, output, target=1, threads=threads, aperture=aperture)
                except RuntimeError as error:
                    assert str(error) == "test plot failure"
                else:
                    raise AssertionError("Expected injected plotting failure")
                # The accepted initial loss CSV must already exist despite the plotting failure.
                assert (output/"offset_250m/flat/convergence.csv").is_file()
            run_case(c, "flat", 2, output, target=1, resume=aperture==250.,
                     threads=threads, aperture=aperture)
            check_csv(output/aperture_tag(aperture)/"flat", c)
        run_case(c, "flat", 2, output, target=2, resume=True, threads=threads, aperture=250.)
        rows = check_csv(output/"offset_250m/flat", c)
        assert [int(row["iteration"]) for row in rows] == [0, 1, 2]
        destination = export_comparisons(output)
        with (destination/"by_boundary_flat.csv").open(newline="") as stream:
            wide = list(csv.DictReader(stream))
        assert wide[2]["full"] == "" and wide[2]["offset_500m"] == ""
        assert float(wide[2]["offset_250m"]) == float(rows[2]["J_over_J0"])
        curves = collect_curves(output)
        with (destination/"all_curves_long.csv").open(newline="") as stream:
            long_rows = list(csv.DictReader(stream))
        assert len(long_rows) == sum(len(v) for v in curves.values()) == 7
        # Verify plotting every family with all 9 entries using explicitly synthetic IO fixtures.
        # This tests export completeness; it is not numerical inversion evidence for those entries.
        for aperture in ("full", 500., 250.):
            base = output/aperture_tag(aperture)/"flat"
            for boundary in ("sine", "absorbing"):
                folder = output/aperture_tag(aperture)/boundary
                folder.mkdir()
                shutil.copyfile(base/"convergence.csv", folder/"convergence.csv")
                meta = json.loads((base/"metadata.json").read_text())
                meta.update(case=boundary, status="synthetic_export_test_only")
                atomic_json(folder/"metadata.json", meta)
        export_comparisons(output)
        assert len(collect_curves(output)) == 9
        # Retain QA plots outside the distributed ZIP; clearly labelled as smoke fixtures.
        qa = ROOT/"validation"
        qa.mkdir(exist_ok=True)
        shutil.copyfile(destination/"comparison_by_boundary.png", qa/f"tiny_export_QA_{threads}thread.png")
        try:
            run_case(dict(c, time_weighting="none"), "flat", 2, output, target=2,
                     resume=True, threads=threads, aperture=250.)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed weighting reused old outputs")
        report["csv_checks"] = dict(raw_objective_recomputed_from_saved_data=True,
            all_accepted_iterations_including_zero=True, float_precision_preserved=True,
            plotting_failure_preserves_numeric_csv=True, resume_repairs_outputs=True,
            missing_iterations_remain_blank=True, three_offsets_overlay_tested=True,
            nine_curve_export_with_synthetic_io_fixtures=True, changed_weighting_resume_rejected=True)
    report.update(passed=True, elapsed_s=time.perf_counter()-start)
    (ROOT/"validation").mkdir(exist_ok=True)
    atomic_json(ROOT/"validation"/f"native_{threads}thread.json", report)
    print("TINY TWO-SHOT / MASK / CSV TESTS PASSED", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    main(load_config(), args.threads)
