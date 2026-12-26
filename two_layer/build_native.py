#!/usr/bin/env python3
"""Build the local shared library with a native C++17 compiler; no MPI."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openmp", action="store_true", help="Optional within-shot CPU threads")
    parser.add_argument("--cxx", default=os.environ.get("CXX"),
                        help="C++ compiler executable, e.g. c++, g++, clang++ or cl")
    parser.add_argument("--libomp-prefix", type=Path,
                        help="macOS libomp installation prefix, only needed for --openmp")
    args = parser.parse_args()
    compiler = args.cxx or ("cl" if os.name == "nt" and shutil.which("cl") else "c++")
    if not shutil.which(compiler):
        raise SystemExit("C++ compiler not found. macOS: install Command Line Tools; "
                         "Linux: install g++; Windows: open an x64 Native Tools terminal "
                         "for Visual Studio, or use WSL. Then rerun this command.")
    windows = sys.platform == "win32"
    suffix = "dll" if windows else "dylib" if sys.platform == "darwin" else "so"
    name = f"libfwii.{suffix}"
    source = ROOT / "native/kernel.cpp"
    msvc = Path(compiler).name.lower() in ("cl", "cl.exe")
    # Build in a private directory; failed builds never replace a working library.
    with tempfile.TemporaryDirectory(prefix="fwii_build_") as temp:
        output = Path(temp) / name
        if msvc:
            command = [compiler, "/nologo", "/O2", "/std:c++17", "/EHsc", "/fp:strict", "/LD"]
            if args.openmp:
                command += ["/openmp"]
            command += [str(source), "/link", f"/OUT:{output}"]
        else:
            command = [compiler, "-O3", "-std=c++17", "-ffp-contract=off"]
            if not windows:
                command += ["-fPIC"]
            command += ["-dynamiclib" if sys.platform == "darwin" else "-shared"]
            if args.openmp and sys.platform == "darwin":
                prefix = args.libomp_prefix
                if prefix is None:
                    prefix = next((p for p in (Path("/opt/homebrew/opt/libomp"),
                                               Path("/usr/local/opt/libomp"))
                                   if (p / "include/omp.h").is_file()), None)
                if prefix is None or not (prefix / "include/omp.h").is_file():
                    raise SystemExit("Optional OpenMP requires libomp. Use the default "
                                     "single-thread build, or install libomp and pass --libomp-prefix.")
                command += ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include",
                            f"-L{prefix}/lib", f"-Wl,-rpath,{prefix}/lib", "-lomp"]
            elif args.openmp:
                command += ["-fopenmp"]
            command += [str(source), "-o", str(output)]
        print("Building:", " ".join(command), flush=True)
        subprocess.run(command, cwd=temp, check=True)
        # Test load in a child so Windows releases its DLL handle before copying.
        check = subprocess.run(
            [sys.executable, "-c", "import ctypes,sys; l=ctypes.CDLL(sys.argv[1]); "
             "assert l.fwii_abi_version()==1; print(l.fwii_omp_enabled())", str(output)],
            check=True, capture_output=True, text=True)
        enabled = bool(int(check.stdout.strip()))
        if args.openmp != enabled:
            raise RuntimeError("Compiled OpenMP feature does not match request")
        target = ROOT / "native" / name
        stage = target.with_name(target.name + ".new")
        shutil.copyfile(output, stage)
        os.replace(stage, target)
        report = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      library_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                      platform=platform.platform(), machine=platform.machine(),
                      compiler=compiler, command=command, mpi=False, openmp=enabled,
                      default_threads=1, abi=1, precision="float64",
                      note="Rebuild on each destination; no binaries are distributed.")
        (ROOT / "native/build_info.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
    print("Built:", target, flush=True)


if __name__ == "__main__":
    main()
