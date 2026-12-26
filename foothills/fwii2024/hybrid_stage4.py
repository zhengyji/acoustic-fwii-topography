from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy.sparse as sp

from .types import Grid, Model, Shot
from topopml5.mpi_layout import mpi_prefix


CASE_FORMAT_VERSION = 3
CASE_HEADER = "FWII_HYBRID_CASE_V3"
SUPPORTED_CASE_HEADERS = {
    "FWII_HYBRID_CASE_V1",
    "FWII_HYBRID_CASE_V2",
    CASE_HEADER,
}


def _array_sha256(array: np.ndarray, dtype: np.dtype | type) -> str:
    """Hash canonical array bytes together with shape and dtype metadata."""
    data = np.ascontiguousarray(array, dtype=dtype)
    digest = hashlib.sha256()
    digest.update(str(data.dtype).encode("ascii"))
    digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
    digest.update(memoryview(data).cast("B"))
    return digest.hexdigest()


def _combined_array_sha256(
    arrays: Iterable[tuple[np.ndarray, np.dtype | type]],
) -> str:
    digest = hashlib.sha256()
    for array, dtype in arrays:
        digest.update(bytes.fromhex(_array_sha256(array, dtype)))
    return digest.hexdigest()


def _write_raw(path: Path, array: np.ndarray, dtype: np.dtype | type) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(array, dtype=dtype)
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.tofile(temporary)
    temporary.replace(path)


def _write_csr(directory: Path, name: str, matrix: sp.spmatrix) -> dict[str, object]:
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    if csr.shape[0] != csr.shape[1]:
        raise ValueError(f"{name} must be square, got {csr.shape}")
    _write_raw(directory / f"{name}.rowptr.i64", csr.indptr, np.int64)
    _write_raw(directory / f"{name}.colind.i64", csr.indices, np.int64)
    _write_raw(directory / f"{name}.values.f64", csr.data, np.float64)

    transpose = csr.transpose().tocsr(copy=True)
    transpose.sum_duplicates()
    transpose.sort_indices()
    _write_raw(directory / f"{name}_t.rowptr.i64", transpose.indptr, np.int64)
    _write_raw(directory / f"{name}_t.colind.i64", transpose.indices, np.int64)
    _write_raw(directory / f"{name}_t.values.f64", transpose.data, np.float64)
    return {
        "rows": int(csr.shape[0]),
        "cols": int(csr.shape[1]),
        "nnz": int(csr.nnz),
        "transpose_nnz": int(transpose.nnz),
        "sha256": _combined_array_sha256(
            [
                (csr.indptr, np.int64),
                (csr.indices, np.int64),
                (csr.data, np.float64),
                (transpose.indptr, np.int64),
                (transpose.indices, np.int64),
                (transpose.data, np.float64),
            ]
        ),
    }


def _model_arrays(prefix: str, model: Model, directory: Path) -> dict[str, object]:
    if model.cpml is None:
        raise ValueError("the Stage-4 backend currently requires CPML")
    if float(model.cpml.kappa_max) != 1.0:
        raise ValueError("the Stage-4 backend requires cpml_kappa_max=1")
    arrays = {
        "velocity": np.asarray(model.velocity),
        "gx": np.asarray(model.gx),
        "gz": np.asarray(model.gz),
        "cpml_ax": np.ravel(model.cpml.a_x),
        "cpml_bx": np.ravel(model.cpml.b_x),
        "cpml_az": np.ravel(model.cpml.a_z),
        "cpml_bz": np.ravel(model.cpml.b_z),
    }
    for name, array in arrays.items():
        _write_raw(directory / f"{prefix}_{name}.f64", array, np.float64)
    return {
        "velocity_min": float(np.min(model.velocity)),
        "velocity_max": float(np.max(model.velocity)),
        "cpml_alpha_max": float(model.cpml.alpha_max),
        "cpml_kappa_max": float(model.cpml.kappa_max),
        "sha256": _combined_array_sha256(
            [(array, np.float64) for array in arrays.values()]
        ),
    }


def _case_signature(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def export_hybrid_case(
    case_dir: Path,
    *,
    grid: Grid,
    geometry,
    true_model: Model,
    inversion_model: Model,
    true_rx: np.ndarray,
    true_rz: np.ndarray,
    shots: list[Shot],
    receiver_lists: list[np.ndarray],
    data_weights: list[np.ndarray] | None = None,
    data_weight_description: dict[str, object] | None = None,
    inversion_data_mode: str = "full",
    checkpoint_interval: int,
    wavefield_dtype: np.dtype | type,
    source_description: dict[str, object] | None = None,
) -> dict[str, object]:
    """Export a self-contained binary case consumed by the C++/MPI backend.

    The Taylor/IBM matrices are built by the validated Python implementation once,
    then applied by specialized C++ CSR kernels at every time step. This preserves
    the exact discrete operator while removing Python/SciPy from the propagation loop.
    """
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    static_dir = case_dir / "static"
    static_dir.mkdir(exist_ok=True)

    if checkpoint_interval <= 0:
        raise ValueError("Stage-4 production backend requires checkpoint_interval > 0")
    derivative_dtype = np.dtype(wavefield_dtype)
    if derivative_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("wavefield_dtype must be float32 or float64")
    if len(shots) != len(receiver_lists):
        raise ValueError("shots and receiver_lists must have equal lengths")
    if inversion_data_mode != "full":
        raise ValueError("inversion_data_mode must be full")
    if np.asarray(true_rx).shape != (grid.nz, grid.nx):
        raise ValueError("true_rx shape mismatch")
    if np.asarray(true_rz).shape != (grid.nz, grid.nx):
        raise ValueError("true_rz shape mismatch")

    active = np.asarray(geometry.active, dtype=np.uint8)
    _write_raw(static_dir / "active.u8", active, np.uint8)
    _write_raw(static_dir / "true_rx.f64", true_rx, np.float64)
    _write_raw(static_dir / "true_rz.f64", true_rz, np.float64)

    true_stats = _model_arrays("true", true_model, static_dir)
    inversion_stats = _model_arrays("inv", inversion_model, static_dir)

    matrix_stats = {
        "dx": _write_csr(static_dir, "corr_dx", geometry.dx_correction),
        "dz": _write_csr(static_dir, "corr_dz", geometry.dz_correction),
        "dxx": _write_csr(static_dir, "corr_dxx", geometry.dxx_correction),
        "dzz": _write_csr(static_dir, "corr_dzz", geometry.dzz_correction),
    }

    source_iz = np.asarray([shot.iz for shot in shots], dtype=np.int32)
    source_ix = np.asarray([shot.ix for shot in shots], dtype=np.int32)
    source_scale = np.asarray([shot.scale for shot in shots], dtype=np.float64)
    wavelet = np.asarray(shots[0].wavelet, dtype=np.float64)
    for index, shot in enumerate(shots):
        if len(shot.wavelet) != grid.nt:
            raise ValueError(f"shot {index} wavelet length differs from nt")
        if not np.array_equal(np.asarray(shot.wavelet), wavelet):
            raise ValueError("Stage-4 backend currently expects one shared wavelet")
    _write_raw(static_dir / "source_iz.i32", source_iz, np.int32)
    _write_raw(static_dir / "source_ix.i32", source_ix, np.int32)
    _write_raw(static_dir / "source_scale.f64", source_scale, np.float64)
    _write_raw(static_dir / "wavelet.f64", wavelet, np.float64)

    receiver_offsets = [0]
    receiver_iz_parts: list[np.ndarray] = []
    receiver_ix_parts: list[np.ndarray] = []
    for index, receivers in enumerate(receiver_lists):
        receivers = np.asarray(receivers, dtype=np.int64)
        if receivers.ndim != 2 or receivers.shape[1] != 2:
            raise ValueError(f"receiver list {index} must have shape (n,2)")
        receiver_iz_parts.append(receivers[:, 0].astype(np.int32, copy=False))
        receiver_ix_parts.append(receivers[:, 1].astype(np.int32, copy=False))
        receiver_offsets.append(receiver_offsets[-1] + len(receivers))
    receiver_iz = np.concatenate(receiver_iz_parts) if receiver_iz_parts else np.empty(0, np.int32)
    receiver_ix = np.concatenate(receiver_ix_parts) if receiver_ix_parts else np.empty(0, np.int32)
    receiver_offsets_array = np.asarray(receiver_offsets, dtype=np.int64)
    _write_raw(static_dir / "receiver_offsets.i64", receiver_offsets_array, np.int64)
    _write_raw(static_dir / "receiver_iz.i32", receiver_iz, np.int32)
    _write_raw(static_dir / "receiver_ix.i32", receiver_ix, np.int32)

    data_weight_dir = static_dir / "data_weights"
    data_weight_hashes: list[str] = []
    data_weight_mode = "none"
    data_weight_stats: dict[str, object] = {
        "mode": "none",
        "description": data_weight_description or {},
    }
    if data_weights is None:
        shutil.rmtree(data_weight_dir, ignore_errors=True)
    else:
        if len(data_weights) != len(receiver_lists):
            raise ValueError("data_weights and receiver_lists must have equal lengths")
        data_weight_mode = "provided"
        shutil.rmtree(data_weight_dir, ignore_errors=True)
        data_weight_dir.mkdir(parents=True, exist_ok=True)
        sum_weight_squared = 0.0
        min_weight = np.inf
        max_weight = -np.inf
        for index, (weights, receivers) in enumerate(zip(data_weights, receiver_lists)):
            array = np.asarray(weights, dtype=np.float64)
            expected_shape = (grid.nt, len(receivers))
            if array.shape != expected_shape:
                raise ValueError(
                    f"data weight {index} has shape {array.shape}, "
                    f"expected {expected_shape}"
                )
            if not np.all(np.isfinite(array)):
                raise ValueError(f"data weight {index} contains non-finite values")
            if float(np.min(array)) < -1.0e-12 or float(np.max(array)) > 1.0 + 1.0e-12:
                raise ValueError(f"data weight {index} must lie in [0,1]")
            clipped = np.clip(array, 0.0, 1.0)
            _write_raw(data_weight_dir / f"shot_{index:04d}.f64", clipped, np.float64)
            data_weight_hashes.append(_array_sha256(clipped, np.float64))
            sum_weight_squared += float(np.sum(clipped * clipped))
            min_weight = min(min_weight, float(np.min(clipped)))
            max_weight = max(max_weight, float(np.max(clipped)))
        data_weight_stats = {
            "mode": data_weight_mode,
            "description": data_weight_description or {},
            "shot_hashes": data_weight_hashes,
            "sum_weight_squared": sum_weight_squared,
            "min_weight": float(min_weight),
            "max_weight": float(max_weight),
        }

    signature_payload: dict[str, object] = {
        "format_version": CASE_FORMAT_VERSION,
        "nx": int(grid.nx),
        "nz": int(grid.nz),
        "nt": int(grid.nt),
        "dx": float(grid.dx),
        "dz": float(grid.dz),
        "dt": float(grid.dt),
        "order": int(grid.order),
        "nshots": len(shots),
        "receiver_counts": [int(len(item)) for item in receiver_lists],
        "checkpoint_interval": int(checkpoint_interval),
        "derivative_dtype": derivative_dtype.name,
        "matrix_nnz": {name: stats["nnz"] for name, stats in matrix_stats.items()},
        "true_velocity_min_max": [true_stats["velocity_min"], true_stats["velocity_max"]],
        "inv_velocity_min_max": [inversion_stats["velocity_min"], inversion_stats["velocity_max"]],
        "source_indices": [[int(item.iz), int(item.ix)] for item in shots],
        "source_description": source_description or {},
        "content_sha256": {
            "active": _array_sha256(active, np.uint8),
            "true_rx": _array_sha256(true_rx, np.float64),
            "true_rz": _array_sha256(true_rz, np.float64),
            "true_model": true_stats["sha256"],
            "inversion_model": inversion_stats["sha256"],
            "ibm_matrices": {
                name: stats["sha256"] for name, stats in matrix_stats.items()
            },
            "acquisition": _combined_array_sha256(
                [
                    (source_iz, np.int32),
                    (source_ix, np.int32),
                    (source_scale, np.float64),
                    (wavelet, np.float64),
                    (receiver_offsets_array, np.int64),
                    (receiver_iz, np.int32),
                    (receiver_ix, np.int32),
                ]
            ),
        },
    }
    signature = _case_signature(signature_payload)
    previous_signature_path = case_dir / "case.signature"
    previous_signature = (
        previous_signature_path.read_text(encoding="utf-8").strip()
        if previous_signature_path.exists()
        else None
    )
    if previous_signature is not None and previous_signature != signature:
        shutil.rmtree(case_dir / "observed", ignore_errors=True)

    meta_lines = [
        CASE_HEADER,
        f"format_version={CASE_FORMAT_VERSION}",
        f"nx={grid.nx}",
        f"nz={grid.nz}",
        f"nt={grid.nt}",
        f"dx={grid.dx:.17g}",
        f"dz={grid.dz:.17g}",
        f"dt={grid.dt:.17g}",
        f"order={grid.order}",
        f"nshots={len(shots)}",
        f"total_receivers={int(receiver_offsets[-1])}",
        f"checkpoint_interval={int(checkpoint_interval)}",
        f"derivative_float_bytes={derivative_dtype.itemsize}",
        f"data_weight_mode={data_weight_mode}",
        f"inversion_data_mode={inversion_data_mode}",
        f"signature={signature}",
    ]
    temporary_meta = case_dir / "case.meta.tmp"
    temporary_meta.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")
    temporary_meta.replace(case_dir / "case.meta")
    previous_signature_path.write_text(signature + "\n", encoding="utf-8")

    manifest: dict[str, object] = {
        **signature_payload,
        "signature": signature,
        "case_dir": str(case_dir),
        "matrix_stats": matrix_stats,
        "true_model": true_stats,
        "inversion_model": inversion_stats,
        "data_weights": data_weight_stats,
        "inversion_data_mode": inversion_data_mode,
        "files": sorted(
            str(path.relative_to(case_dir))
            for path in case_dir.rglob("*")
            if path.is_file()
        ),
    }
    temporary_manifest = case_dir / "manifest.json.tmp"
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_manifest.replace(case_dir / "manifest.json")
    return manifest


@dataclass
class HybridEvaluation:
    objective: float
    residual_norm: float
    data_norm: float
    gradient_rx: np.ndarray
    gradient_rz: np.ndarray
    wall_seconds: float
    backend_stats: dict[str, object]


class HybridBackendRunner:
    def __init__(
        self,
        *,
        executable: Path,
        case_dir: Path,
        mpi_ranks: int,
        omp_threads: int,
        launcher: str = "mpirun",
        ranks_per_node: int | None = None,
        ranks_per_package: int | None = None,
        report_bindings: bool = False,
        extra_mpi_args: Iterable[str] = (),
        omp_places: str = "cores",
        omp_proc_bind: str = "close",
    ) -> None:
        self.executable = Path(executable).resolve()
        self.case_dir = Path(case_dir).resolve()
        self.mpi_ranks = int(mpi_ranks)
        self.omp_threads = int(omp_threads)
        self.launcher = str(launcher)
        self.ranks_per_node = int(ranks_per_node or mpi_ranks)
        self.ranks_per_package = ranks_per_package
        self.report_bindings = bool(report_bindings)
        self.extra_mpi_args = tuple(str(item) for item in extra_mpi_args)
        self.omp_places = str(omp_places)
        self.omp_proc_bind = str(omp_proc_bind)
        if self.mpi_ranks < 1 or self.omp_threads < 1:
            raise ValueError("mpi_ranks and omp_threads must be positive")
        if not self.omp_places:
            raise ValueError("omp_places must not be empty")
        if self.omp_proc_bind not in {"close", "spread", "master", "primary", "false", "true"}:
            raise ValueError(
                "omp_proc_bind must be close, spread, master, primary, false, or true"
            )
        if not self.executable.exists():
            raise FileNotFoundError(f"hybrid backend not found: {self.executable}")
        self.meta = self._read_meta()

    def _read_meta(self) -> dict[str, str]:
        path = self.case_dir / "case.meta"
        if not path.exists():
            raise FileNotFoundError(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or lines[0].strip() not in SUPPORTED_CASE_HEADERS:
            raise ValueError(f"unsupported case metadata: {path}")
        result: dict[str, str] = {}
        for line in lines[1:]:
            if not line.strip():
                continue
            key, value = line.split("=", 1)
            result[key.strip()] = value.strip()
        return result

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.meta["nz"]), int(self.meta["nx"])

    @property
    def nt(self) -> int:
        return int(self.meta["nt"])

    @property
    def nshots(self) -> int:
        return int(self.meta["nshots"])

    def _command(
        self,
        backend_args: list[str],
        *,
        mpi_ranks: int | None = None,
        ranks_per_node: int | None = None,
    ) -> list[str]:
        ranks = int(self.mpi_ranks if mpi_ranks is None else mpi_ranks)
        ppr = int(self.ranks_per_node if ranks_per_node is None else ranks_per_node)
        if ranks < 1 or ppr < 1:
            raise ValueError("mpi_ranks and ranks_per_node must be positive")
        executable_and_args = [str(self.executable), "--case", str(self.case_dir), *backend_args]
        if self.launcher == "serial" or ranks == 1 and self.launcher == "none":
            return executable_and_args
        if self.launcher == "srun":
            return [
                "srun",
                "--ntasks",
                str(ranks),
                "--cpus-per-task",
                str(self.omp_threads),
                "--cpu-bind=cores",
                *self.extra_mpi_args,
                *executable_and_args,
            ]
        if self.launcher != "mpirun":
            raise ValueError("launcher must be mpirun, srun, serial, or none")
        command = mpi_prefix(ranks, self.omp_threads, ppr, self.ranks_per_package)
        if self.report_bindings:
            command.append("--report-bindings")
        command.extend(self.extra_mpi_args)
        command.extend(executable_and_args)
        return command

    def _run(
        self,
        backend_args: list[str],
        *,
        log_path: Path | None = None,
        mpi_ranks: int | None = None,
        ranks_per_node: int | None = None,
    ) -> None:
        environment = os.environ.copy()
        environment["OMP_NUM_THREADS"] = str(self.omp_threads)
        environment["OMP_PLACES"] = self.omp_places
        environment["OMP_PROC_BIND"] = self.omp_proc_bind
        environment.setdefault("OMP_DYNAMIC", "FALSE")
        environment.setdefault("OPENBLAS_NUM_THREADS", "1")
        environment.setdefault("MKL_NUM_THREADS", "1")
        environment.setdefault("NUMEXPR_NUM_THREADS", "1")
        command = self._command(
            backend_args, mpi_ranks=mpi_ranks, ranks_per_node=ranks_per_node
        )
        print("[hybrid command] " + " ".join(command), flush=True)
        start = time.perf_counter()
        if log_path is None:
            completed = subprocess.run(command, env=environment, check=False)
        else:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write("\n$ " + " ".join(command) + "\n")
                stream.flush()
                completed = subprocess.run(
                    command,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        elapsed = time.perf_counter() - start
        if completed.returncode != 0:
            raise RuntimeError(
                f"hybrid backend failed with exit code {completed.returncode}; "
                f"elapsed={elapsed:.3f}s"
            )
        print(f"[hybrid backend] elapsed={elapsed:.3f} s", flush=True)

    def observed_complete(self) -> bool:
        observed_dir = self.case_dir / "observed"
        complete_path = observed_dir / "COMPLETE"
        if not complete_path.exists():
            return False
        complete: dict[str, str] = {}
        try:
            for line in complete_path.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    complete[key.strip()] = value.strip()
        except OSError:
            return False
        if complete.get("signature") != self.meta.get("signature"):
            return False
        counts = self.receiver_counts()
        for ishot, nrec in enumerate(counts):
            path = observed_dir / f"shot_{ishot:04d}.f64"
            expected_bytes = self.nt * int(nrec) * np.dtype(np.float64).itemsize
            try:
                if path.stat().st_size != expected_bytes:
                    return False
            except OSError:
                return False
        return True

    def generate_observed(self, *, force: bool = False, log_path: Path | None = None) -> None:
        if force:
            shutil.rmtree(self.case_dir / "observed", ignore_errors=True)
        if self.observed_complete():
            print("[hybrid observed] reusing complete observed-data cache", flush=True)
            return
        self._run(["--mode", "generate-observed"], log_path=log_path)
        if not self.observed_complete():
            raise RuntimeError("backend returned without a complete observed cache")

    def receiver_counts(self) -> np.ndarray:
        offsets = np.fromfile(
            self.case_dir / "static" / "receiver_offsets.i64", dtype=np.int64
        )
        if offsets.size != self.nshots + 1:
            raise ValueError("receiver offset file is inconsistent with nshots")
        return np.diff(offsets)

    def load_observed_shot(self, shot_index: int) -> np.ndarray:
        counts = self.receiver_counts()
        nrec = int(counts[shot_index])
        data = np.fromfile(
            self.case_dir / "observed" / f"shot_{shot_index:04d}.f64",
            dtype=np.float64,
        )
        expected = self.nt * nrec
        if data.size != expected:
            raise ValueError(
                f"observed shot {shot_index} has {data.size} values, expected {expected}"
            )
        return data.reshape((self.nt, nrec))

    def evaluate(
        self,
        rx: np.ndarray,
        rz: np.ndarray,
        *,
        work_dir: Path,
        log_path: Path | None = None,
        keep_raw_files: bool = False,
        time_filter: dict[str, float | str] | None = None,
        trace_energies: bool = False,
    ) -> HybridEvaluation:
        # Per-evaluation arguments leave the validated case files untouched.
        # None is the exact legacy/full-band path, without any FFT roundtrip.
        filter_args: list[str] = []
        if time_filter == {"operator": "shot3_broad_shape_v1"}:
            filter_args = ["--matched-broad"]
        elif time_filter == {"operator": "fs_ab_gaussian_smooth_v1"}:
            filter_args = ["--matched-gaussian"]
        elif time_filter is not None and time_filter.get("operator") == "butterworth3_lowpass":
            if set(time_filter) != {"operator", "cutoff_hz"}:
                raise ValueError("Butterworth filter requires a cutoff_hz")
            cutoff = float(time_filter["cutoff_hz"])
            if not 0 < cutoff < 0.5 / float(self.meta["dt"]):
                raise ValueError("Butterworth cutoff must be between zero and Nyquist")
            filter_args = ["--butterworth3-hz", repr(cutoff)]
        elif time_filter is not None:
            vz = time_filter.get("operator") == "vz_shot31_v1"
            gaussian_lowpass = time_filter.get("operator") == "fs_ab_gaussian_lowpass_v1"
            if set(time_filter) != ({"pass_hz","stop_hz","operator"} if vz or gaussian_lowpass else {"pass_hz","stop_hz"}):
                raise ValueError("time_filter must contain exactly pass_hz and stop_hz")
            pass_hz, stop_hz = float(time_filter["pass_hz"]), float(time_filter["stop_hz"])
            dt = float(self.meta["dt"])
            if not (np.isfinite(pass_hz) and np.isfinite(stop_hz) and
                    0.0 < pass_hz < stop_hz < 0.5 / dt):
                raise ValueError("time_filter requires 0 < pass_hz < stop_hz < Nyquist")
            filter_args = ["--time-filter-pass-hz", repr(pass_hz),
                           "--time-filter-stop-hz", repr(stop_hz)]
            if vz:
                filter_args.append("--vz-six-window")
            if gaussian_lowpass:
                filter_args.append("--gaussian-lowpass")
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        nz, nx = self.shape
        if np.asarray(rx).shape != (nz, nx) or np.asarray(rz).shape != (nz, nx):
            raise ValueError("rx/rz shape does not match the exported case")
        if trace_energies:
            if filter_args != ["--matched-gaussian"]:
                raise ValueError("Trace energies require the matched Gaussian filter")
            filter_args.append("--trace-energies")
            for path in work_dir.glob("trace_energy_*.f64"):
                path.unlink()
        _write_raw(work_dir / "rx.f64", rx, np.float64)
        _write_raw(work_dir / "rz.f64", rz, np.float64)
        for stale in ("grad_rx.f64", "grad_rz.f64", "stats.json", "COMPLETE"):
            try:
                (work_dir / stale).unlink()
            except FileNotFoundError:
                pass
        self._run(
            [
                "--mode",
                "evaluate",
                "--rx",
                str(work_dir / "rx.f64"),
                "--rz",
                str(work_dir / "rz.f64"),
                "--output",
                str(work_dir),
            ] + filter_args,
            log_path=log_path,
        )
        if not (work_dir / "COMPLETE").exists():
            raise RuntimeError("backend evaluation did not write COMPLETE")
        if trace_energies:
            for shot, nrec in enumerate(self.receiver_counts()):
                path = work_dir / f"trace_energy_{shot:04d}.f64"
                if not path.is_file() or path.stat().st_size != int(nrec) * 2 * np.dtype(np.float64).itemsize:
                    raise RuntimeError(f"Missing or incomplete trace energies for shot {shot}")
        stats = json.loads((work_dir / "stats.json").read_text(encoding="utf-8"))
        gradient_rx = np.fromfile(work_dir / "grad_rx.f64", dtype=np.float64)
        gradient_rz = np.fromfile(work_dir / "grad_rz.f64", dtype=np.float64)
        expected = nz * nx
        if gradient_rx.size != expected or gradient_rz.size != expected:
            raise ValueError("backend gradient files have the wrong size")
        result = HybridEvaluation(
            objective=float(stats["objective"]),
            residual_norm=float(stats["residual_norm"]),
            data_norm=float(stats["data_norm"]),
            gradient_rx=gradient_rx.reshape((nz, nx)),
            gradient_rz=gradient_rz.reshape((nz, nx)),
            wall_seconds=float(stats.get("wall_seconds", np.nan)),
            backend_stats=stats,
        )
        if not keep_raw_files:
            for name in ("rx.f64", "rz.f64", "grad_rx.f64", "grad_rz.f64", "COMPLETE"):
                try:
                    (work_dir / name).unlink()
                except FileNotFoundError:
                    pass
        return result

    def forward_shot(
        self,
        shot_index: int,
        rx: np.ndarray,
        rz: np.ndarray,
        *,
        work_dir: Path,
        log_path: Path | None = None,
        keep_raw_files: bool = False,
    ) -> np.ndarray:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        _write_raw(work_dir / "snapshot_rx.f64", rx, np.float64)
        _write_raw(work_dir / "snapshot_rz.f64", rz, np.float64)
        output_path = work_dir / f"synthetic_shot_{shot_index:04d}.f64"
        try:
            output_path.unlink()
        except FileNotFoundError:
            pass
        # A snapshot needs only one shot. Launch one MPI rank instead of loading
        # the model and sparse operators on every production rank.
        self._run(
            [
                "--mode",
                "forward-shot",
                "--shot",
                str(int(shot_index)),
                "--rx",
                str(work_dir / "snapshot_rx.f64"),
                "--rz",
                str(work_dir / "snapshot_rz.f64"),
                "--output-file",
                str(output_path),
            ],
            log_path=log_path,
            mpi_ranks=1,
            ranks_per_node=1,
        )
        nrec = int(self.receiver_counts()[shot_index])
        data = np.fromfile(output_path, dtype=np.float64)
        if data.size != self.nt * nrec:
            raise ValueError("forward-shot output has the wrong size")
        result = data.reshape((self.nt, nrec))
        if not keep_raw_files:
            for path in (
                work_dir / "snapshot_rx.f64",
                work_dir / "snapshot_rz.f64",
                output_path,
            ):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
        return result
