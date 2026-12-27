# Acoustic full-wavefield inversion imaging beneath an irregular free surface

Code accompanying *Acoustic Full-Wavefield Inversion Imaging in the Presence of an Irregular Free Surface* by Zhengyu Ji, Thomas Bohlen, Yang Li and Yong Chen.

The two-dimensional acoustic solver propagates pressure on a Cartesian grid. An immersed boundary represents the free surface. The inversion updates horizontal and vertical vector reflectivity at fixed migration velocity, using the discrete adjoint and a limited-memory quasi-Newton method.

## Examples

| Paper section | Directory | What to run |
|---|---|---|
| 3 | [Two-layer model](two_layer/) | Generate three rectangular uplifts and compare absorbing, planar and sinusoidal top boundaries. |
| 4 | [Canadian Foothills](foothills/) | Prepare the input grid and compare pressure gathers and spectra. |
| 4.1 | [Canadian Foothills](foothills/) | Compare five and 48 shots at full aperture using the true migration velocity. |
| 4.2 | [Canadian Foothills](foothills/) | Compare true and smoothed migration velocities at full aperture using 48 shots. |
| 4.3 | [Canadian Foothills](foothills/) | Compare fixed-band and multiscale inversion at a maximum offset of 510 m. |

Start with the two-layer example. Its small numerical test and the Foothills solver tests both run without external seismic data. The full Foothills experiment requires a separately obtained [velocity grid](foothills/MODEL.md).

## Quick check

Run each example from its own directory. Each contains the numerical modules for its own experiments.

```bash
cd two_layer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_native.py
python run.py --smoke
```

See the two directory guides for the production parameters and outputs. The code generates the synthetic observations and inversion products. The archive excludes raw shot records, the third-party velocity grid, saved inversion volumes, manuscript files and site-specific batch scripts. The examples generate numerical results and diagnostic plots. Publication layouts, annotations and illustrative ray diagrams are separate from these scripts.
