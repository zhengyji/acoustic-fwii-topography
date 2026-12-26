# Acoustic full-wavefield inversion imaging beneath an irregular free surface

Code accompanying *Acoustic Full-Wavefield Inversion Imaging in the Presence of an Irregular Free Surface* by Zhengyu Ji, Thomas Bohlen, Yang Li and Yong Chen.

The two-dimensional acoustic solver propagates pressure on a Cartesian grid. An immersed boundary represents the free surface. The inversion updates horizontal and vertical vector reflectivity at fixed migration velocity, using the discrete adjoint and a limited-memory quasi-Newton method.

## Examples

| Paper | Directory | What to run |
|---|---|---|
| Section 3, Figs 2–5 | [Two-layer model](two_layer/) | Generate three rectangular uplifts and compare absorbing, planar and sinusoidal top boundaries. |
| Section 4, Figs 6–8 | [Canadian Foothills](foothills/) | Prepare the input grid and compare pressure gathers and spectra. |
| Sections 4.1–4.2, Figs 9–14 | [Canadian Foothills](foothills/) | Compare five and 48 shots at full aperture with exact and smoothed migration velocities. |
| Section 4.3, Fig. 15 | [Canadian Foothills](foothills/) | Compare fixed-band and multiscale inversion at a maximum offset of 510 m. |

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
