"""Double-precision C++ time loop; original Python/SciPy operator assembly."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from checkpoint_solver import CheckpointSolver

ROOT = Path(__file__).resolve().parent
D = ct.POINTER(ct.c_double)
I = ct.POINTER(ct.c_int32)
L = ct.POINTER(ct.c_int64)


class CSR(ct.Structure):
    _fields_ = [("n", ct.c_int64), ("row", L), ("col", I), ("val", D)]


class Spec(ct.Structure):
    _fields_ = [(k, ct.c_int64) for k in ("n", "m", "nt", "nr", "source", "block")] + [
        ("dt", ct.c_double), ("scale", ct.c_double),
        ("gradient", ct.c_int32), ("threads", ct.c_int32)]


def ptr(array):
    return None if array is None else array.ctypes.data_as(D)


class SparseView:
    def __init__(self, matrix):
        matrix = matrix.tocsr()
        matrix.sort_indices()
        if max(matrix.shape) >= 2**31:
            raise ValueError("Native column index limit exceeded")
        self.row = np.ascontiguousarray(matrix.indptr, dtype=np.int64)
        self.col = np.ascontiguousarray(matrix.indices, dtype=np.int32)
        self.val = np.ascontiguousarray(matrix.data, dtype=np.float64)
        self.csr = CSR(matrix.shape[0], self.row.ctypes.data_as(L),
                       self.col.ctypes.data_as(I), ptr(self.val))


_library = None


def library():
    global _library
    if _library is not None:
        return _library
    suffix = "dll" if sys.platform == "win32" else "dylib" if sys.platform == "darwin" else "so"
    file = ROOT / "native" / f"libfwii.{suffix}"
    info_file = ROOT / "native" / "build_info.json"
    if not file.exists() or not info_file.exists():
        raise RuntimeError("C++ backend is not built. Run: python build_native.py")
    info = json.loads(info_file.read_text(encoding="utf-8"))
    for key, path in (("source_sha256", ROOT / "native/kernel.cpp"),
                      ("library_sha256", file)):
        if info[key] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError("Native library/source mismatch; rerun python build_native.py")
    lib = ct.CDLL(str(file))
    lib.fwii_error.restype = ct.c_char_p
    lib.fwii_abi_version.restype = ct.c_int
    lib.fwii_omp_enabled.restype = ct.c_int
    if lib.fwii_abi_version() != 1:
        raise RuntimeError("Native ABI mismatch")
    lib.fwii_solve.argtypes = [ct.POINTER(Spec)] + [ct.POINTER(CSR)] * 4 + [
        D, D, D, L, D, D, D, D, D, D, D]
    lib.fwii_solve.restype = ct.c_int
    _library = lib
    return lib


class NativeSolver(CheckpointSolver):
    def __init__(self, problem, block_size, threads=1):
        self.lib = library()
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if threads > 1 and not self.lib.fwii_omp_enabled():
            raise RuntimeError("For --threads >1, rebuild: python build_native.py --openmp")
        self.threads = threads
        super().__init__(problem, block_size)
        self.native_dx = SparseView(self.dx)
        self.native_dz = SparseView(self.dz)
        self.native_receivers = np.ascontiguousarray(self.receivers, dtype=np.int64)

    def _solve(self, matrix, nt, observed=None, scale=1.):
        nt = self.grid.nt if nt is None else nt
        if not isinstance(nt, (int, np.integer)) or not 1 <= nt <= self.grid.nt:
            raise ValueError("nt must be between 1 and the configured number of samples")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Loss normalization must be finite and positive")
        a = SparseView(matrix)
        transpose = SparseView(matrix.T) if observed is not None else None
        data = np.empty((nt, len(self.receivers)), dtype=np.float64)
        obs = None if observed is None else np.ascontiguousarray(observed[:nt], dtype=np.float64)
        if obs is not None and (obs.shape != data.shape or not np.isfinite(obs).all()):
            raise ValueError("Observed record has invalid dimensions or samples")
        spec = Spec(self.nspace, self.nstate, nt, len(self.receivers), self.source_index,
                    self.block_size, self.grid.dt, scale, int(obs is not None), self.threads)
        gx = np.empty(self.nspace) if obs is not None else None
        gz = np.empty(self.nspace) if obs is not None else None
        loss = ct.c_double()
        mask = np.ascontiguousarray(self.problem.active_mask_for_shot(self.shot), dtype=np.float64)
        code = self.lib.fwii_solve(
            ct.byref(spec), ct.byref(a.csr), ct.byref(transpose.csr) if transpose else None,
            ct.byref(self.native_dx.csr), ct.byref(self.native_dz.csr),
            ptr(self.previous_coefficient), ptr(self.c), ptr(self.source),
            self.native_receivers.ctypes.data_as(L), ptr(self.problem.objective.weights_squared),
            ptr(mask), ptr(obs), ptr(data), ct.byref(loss), ptr(gx), ptr(gz))
        if code:
            exception = FloatingPointError if code == 1 else RuntimeError
            raise exception(self.lib.fwii_error().decode())
        return loss.value, (gx, gz), data

    def forward(self, matrix, nt=None, checkpoints=False):
        if checkpoints:
            raise ValueError("Native checkpoints stay in C++; call evaluate for the gradient")
        return self._solve(matrix, nt)[2], []

    def evaluate(self, rx, rz, observed, loss_scale=1., nt=None):
        return self._solve(self.matrix(rx, rz), nt, observed, loss_scale)
