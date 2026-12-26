# Preparing the Canadian Foothills model

The Canadian Foothills example uses the model described by S. H. Gray and
K. J. Marfurt (1995), *Migration from topography: Improving the near-surface
image*, Canadian Journal of Exploration Geophysics **31**(1–2), 18–24.
This reference describes the model. The original velocity grid and derived
fields are not distributed here. Obtain an authorized copy of the input
velocity grid separately. The paper driver verifies the exact prepared fields before a production run. It rejects a different grid.

## Input used in the paper

| Property | Value |
|---|---|
| File | `v.bin`, headerless, 6,672,000 bytes |
| Samples | Little-endian 32-bit floating-point P-wave velocities in m/s |
| Storage | 1,668 successive columns, each with 1,000 depth samples, shallowest first |
| Original grid | 15 m between columns, 10 m between depth samples |
| Surface marker | Leading values of 4,000 ± 0.5 m/s in each column |
| SHA-256 | `1ca6e1b193db9a063c40e09027f92d654af568d65f35ccdb84ecc3097ac56baa` |

## Run

From the `foothills/` directory, with NumPy, SciPy, Matplotlib and the
included `fwii2024` package available, run

```bash
python3 prepare_canadian_foothills_15m.py --source /path/to/v.bin
```

The script replaces the air marker with the first subsurface velocity in
each column before interpolation. It resamples velocities to a 15 m square
grid and places the surface halfway between adjacent depth samples.
Density follows Gardner's relation, with the numerical values given by
`rho = 310 * Vp**0.25` for Vp in m/s and density in kg/m³.

The output directory `data/canadian_foothills_15m/` contains
`canadian_foothills_15m_fields.npz`, a JSON file with the input checksum
and model statistics, and preview plots. The inversion uses the grid,
velocity, density, surface and active mask. The reflectivity arrays in
the archive are reference fields for inspection. The solver computes its
own reflectivity after applying the boundary-specific extension.

## Check the prepared grid

Run this check from the same directory with the original input and default
parameters. It checks the input checksum and the physical grid so it does
not depend on the compression library used to write the NPZ archive.

```bash
python3 - <<'PY'
from pathlib import Path
import json
import numpy as np

folder = Path("data/canadian_foothills_15m")
meta = json.loads((folder / "canadian_foothills_15m_metadata.json").read_text())
assert meta["source"]["sha256"] == "1ca6e1b193db9a063c40e09027f92d654af568d65f35ccdb84ecc3097ac56baa"
with np.load(folder / "canadian_foothills_15m_fields.npz", allow_pickle=False) as data:
    x, z = data["x_m"], data["z_m"]
    mask, h = data["active_mask"], data["surface_depth_m"]
    assert mask.shape == (667, 1668) and mask.sum() == 1_007_350
    assert np.array_equal(x, 15 * np.arange(1668))
    assert np.array_equal(z, 15 * np.arange(667))
    assert (h.min(), h.max()) == (202.5, 1732.5)
    assert np.array_equal(mask, z[:, None] > h[None, :])
    for key in ("vp_true_mps", "rho_kgm3", "true_rx_1pm", "true_rz_1pm"):
        assert data[key].shape == mask.shape and np.isfinite(data[key]).all()
print("Input checksum and prepared grid match.")
PY
```
