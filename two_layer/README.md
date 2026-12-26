# Two-layer model with three rectangular uplifts

This example generates the synthetic observations and estimates the two
components of vector reflectivity in Section 3. All model parameters and
acquisition coordinates are in [config.json](config.json). No external
model or seismic data are required.

## Installation and checks

Run the following commands in this directory on a workstation with Python
3.10 or later and a C++17 compiler. The default build uses one CPU thread.
The example needs neither MPI nor a GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_native.py
python run.py --apertures full
python run.py --smoke
```

The first invocation of `run.py` prints the three full-aperture cases.
The smoke test uses a smaller grid to compare the native and Python
solvers, check the gradient against a directional finite difference and
test receiver selection, output and restart. For a geometry preview
without wave propagation, use `python run.py --preview`.

## Full-aperture experiment

```bash
python run.py --run --resume --apertures full --cases absorbing flat sine
```

| Case | Top boundary |
| --- | --- |
| `absorbing` | Convolutional perfectly matched layer |
| `flat` | Planar pressure-release surface at 150 m depth |
| `sine` | Sinusoidal pressure-release surface with mean depth 150 m, amplitude 45 m and wavelength 150 m |

Each case uses sources at (750, 210) and (1250, 210) m and all 201
pressure receivers at 220 m depth. The 20 Hz Ricker source is sampled
at 0.25 ms for a 3 s record. The grid spacing is 5 m. The two layers have
densities of 1000 and 2000 kg/m³ and a common velocity of 1500 m/s.

The inversion fixes the velocity, starts both reflectivity components at
zero and updates them at depths of 250 m and greater. Each case runs for
100 accepted L-BFGS iterations. The residual weight is the square root
of time in seconds. Each objective is normalized by its own initial value.

## Outputs and options

Results are saved under `results_2shot/full/<case>/`. The inputs to the
model, gather and reconstruction comparisons in Section 3 are:

- `model.npz` contains coordinates, true reflectivity, density, velocity and the update mask.
- `observed.npz` contains synthetic observations ordered by shot, time and receiver. Index 0 is the first shot.
- `iteration_100.npz` contains the recovered `rx` and `rz` fields and predicted data.
- `convergence.csv` records the weighted objective and relative misfit at each accepted step.

The solver writes arrays and diagnostic plots at every iteration. Allow
several GB of storage per case. Use `--output PATH` to select another
directory. To resume, repeat the same command with the same code, settings,
backend and thread count. Plot layouts and annotations in the paper were
prepared separately.

Omitting `--apertures full` also runs the optional 500 m and 250 m
maximum-offset tests, for nine cases in total. For multithreaded runs,
build with `python build_native.py --openmp` and add e.g. `--threads 4` to
the smoke test and inversion commands. Each shot runs in sequence.
