# Canadian Foothills

The free-surface (FS) and absorbing-boundary (AB) cases use the same topography. Each case generates its own synthetic observations. The AB solver extends the medium above the surface and uses a local-normal absorbing layer. FS imposes the pressure-release condition with immersed boundary stencils.

## Build and test

Use Python 3.10 or later, NumPy, SciPy, Matplotlib, and a C++17 compiler with OpenMP. From this directory on Linux run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make
python paper.py check --run --output results/check
```

This small test checks the filtered objective gradients on two synthetic 81 by 81 grids, one for each boundary. No Foothills grid is needed. Results go to `results/check/checks.json`. Every run uses a new output directory.

To build with Apple Clang and Homebrew libomp, replace `make` with

```bash
make CXX=clang++ FLAGS="-O3 -std=c++17 -Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp -fno-fast-math -ffp-contract=off"
```

For parallel runs on one compute node, use `make mpi` with Open MPI 5 and a compiler with OpenMP support. Start one Python process and pass `--ranks N --threads M` to the driver. It calls mpirun for the solver. Reserve at least N times M physical cores. The 48-shot full-aperture experiment uses about 15.4 GB per boundary for two copies of the observations alone. The full runs require substantial memory (roughly 11 GiB per concurrent shot for checkpoint and replay arrays alone), disk space and runtime. Use a compute allocation appropriate for the selected rank count. The portable driver does not submit jobs.

## Experiments

Follow [MODEL.md](MODEL.md) to prepare the external grid. The driver checks the prepared fields, independent of ZIP compression. Omit `--run` to print the parameters without starting the solver.

| Name | Shots | Offset | Velocity | Updates | Figures |
|---|---:|---|---|---|---|
| spectra | 3 | up to 6240 m | true | forward only | 7, 8 |
| five-exact | 5 | full | true | 50 | 9–11 |
| five-smoothed | 5 | full | smoothed | 50 | 14 |
| full-exact | 48 | full | true | 50 | 12 |
| full-smoothed | 48 | full | smoothed | 50 | 13 |
| short-direct | 48 | up to 510 m | smoothed | 30 scheduled | 15 |
| short-multiscale | 48 | up to 510 m | smoothed | 5 × 10 | 15 |

For example, after preparing the input, run the following for FS. Repeat with `--boundary AB` for the other boundary.

```bash
python paper.py spectra --boundary FS --run
python gathers.py results/spectra-FS --shot 2
python paper.py five-exact --boundary FS --run
python gathers.py results/five-exact-FS --shot 1 --iteration 50
python paper.py five-smoothed --boundary FS --run
python gathers.py results/five-smoothed-FS --shot 3 --iteration 50
python paper.py full-exact --boundary FS --run
python paper.py full-smoothed --boundary FS --run
python paper.py short-direct --boundary FS --run
python paper.py short-multiscale --boundary FS --run
```

## Interpretation and outputs

All inversions start from zero reflectivity. The top 30 m below the local surface are excluded from updates. The fixed velocity is either the true model or its Gaussian smoothing with a standard deviation of 15 grid points (225 m). The source is a 15 Hz Ricker wavelet. The step is 0.5 ms over 6 s. The full aperture uses all 1668 receivers per shot.

Both predicted and observed data are filtered. FS uses a Gaussian low-pass and AB uses smooth attenuation of low frequencies. For the multiscale run, the first four stages also use raised-cosine transitions at 5–8, 8–12, 12–18 and 18–26 Hz. The fifth uses the same boundary-specific filter as direct inversion. See [the filter definitions](topopml5/multiscale_spec.py). The objective divides half the squared filtered residual norm by the total filtered observed energy. Each stage retains the preceding reflectivity and starts a fresh L-BFGS history.

The driver tests the filters on small grids, checks both gradient components on the full acquisition and stores accepted updates in `case/checkpoints/`. The `rx` and `rz` fields include computational padding. Use `x`, `z` and `surface` from `case/inversion_setup.npz` to select the physical subsurface. The `rz_ncc` column in `case/model_error_history.csv` is the uncentred normalized dot product with the true vertical reflectivity over that domain.

For the comparison in Fig. 15, use the direct FS checkpoint at 30, the direct AB checkpoint at 28 and both multiscale checkpoints at 50. The equal-iteration short-offset comparison in Section 4.2 uses 28. Numerical differences across compilers, parallel reductions and optimizers can affect the search path.

The optional gather utility exports arrays indexed by time and receiver. It computes the mean frequency using spectral power over 0–60 Hz after removing the trace means and applying a Hann window. Predicted and observed gathers use the same boundary-specific filter. Residuals are predicted minus observed, with no display gain applied.
