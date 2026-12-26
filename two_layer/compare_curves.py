#!/usr/bin/env python3
"""Export exact accepted J/J0 samples and compare apertures OR boundaries.

Reads convergence.csv and metadata.json only; no forward solve, no interpolation.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiment import ROOT, CASES, aperture_tag

APERTURES = ("full", "offset_500m", "offset_250m")
APERTURE_LABELS = {"full": "Full aperture", "offset_500m": "|offset| <= 500 m",
                   "offset_250m": "|offset| <= 250 m"}
FIELDS = ["iteration", "J", "J0", "J_over_J0", "elapsed_s"]


def atomic_csv(path, fields, rows):
    temp = path.with_name(path.name+".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def collect_curves(results):
    curves = {}
    signatures = set()
    for aperture in APERTURES:
        for case in CASES:
            directory = Path(results)/aperture/case
            file = directory/"convergence.csv"
            if not file.exists():
                continue
            meta = json.loads((directory/"metadata.json").read_text(encoding="utf-8"))
            if meta["case"] != case or aperture_tag(meta["aperture"]) != aperture or meta["nshots"] != 2:
                raise ValueError(f"Metadata/path mismatch: {file}")
            config = dict(meta["configuration"])
            # Different stopping iterations may be compared; different physics may not.
            for key in ("iterations", "boundary_cases", "apertures"):
                config.pop(key, None)
            signatures.add(json.dumps(config, sort_keys=True))
            with file.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != FIELDS:
                    raise ValueError(f"Unexpected numeric curve columns: {file}")
                rows = [dict(iteration=int(row["iteration"]),
                             **{key: float(row[key]) for key in FIELDS[1:]}) for row in reader]
            if not rows or [row["iteration"] for row in rows] != list(range(len(rows))):
                raise ValueError(f"Missing or repeated accepted iteration: {file}")
            j0 = rows[0]["J0"]
            if not math.isfinite(j0) or j0 <= 0 or rows[0]["J_over_J0"] != 1.:
                raise ValueError(f"Invalid initial normalization: {file}")
            for row in rows:
                if not all(math.isfinite(row[key]) for key in FIELDS[1:]):
                    raise ValueError(f"Nonfinite numeric curve value: {file}")
                if row["J"] < 0 or row["J_over_J0"] < 0 or row["J0"] != j0:
                    raise ValueError(f"Invalid loss or changing J0: {file}")
                if not math.isclose(row["J"]/j0, row["J_over_J0"], rel_tol=2.e-14, abs_tol=1.e-15):
                    raise ValueError(f"J/J0 does not agree with saved ratio: {file}")
            if any(b["J_over_J0"] >= a["J_over_J0"] for a, b in zip(rows, rows[1:])):
                raise ValueError(f"Accepted objective did not strictly decrease: {file}")
            curves[(aperture, case)] = rows
    if len(signatures) > 1:
        raise ValueError("Cannot combine results with different model/acquisition/weighting parameters")
    return curves


def draw_panel(ax, entries, title):
    for index, (label, rows) in enumerate(entries):
        ax.plot([r["iteration"] for r in rows], [r["J_over_J0"] for r in rows],
                color=(".05", ".4", ".65")[index], marker=("o", "s", "^")[index],
                markevery=max(1, len(rows)//12), markersize=3.5, lw=1.5, label=label)
    ax.set(title=title, xlabel="Accepted iteration", ylabel="J / J0")
    ax.grid(alpha=.18)
    if entries:
        ax.legend(fontsize=9)
    else:
        ax.text(.5, .5, "No results yet", transform=ax.transAxes, ha="center")


def write_wide(path, keys, mapping):
    last = max((len(rows) for rows in mapping.values()), default=0)
    rows = []
    for iteration in range(last):
        row = {"iteration": iteration}
        for key in keys:
            data = mapping.get(key, [])
            # Missing iterations remain blank; no padding, interpolation or renormalization.
            row[key] = data[iteration]["J_over_J0"] if iteration < len(data) else ""
        rows.append(row)
    atomic_csv(path, ["iteration"]+list(keys), rows)


def export_comparisons(results, destination=None):
    results = Path(results)
    curves = collect_curves(results)
    if not curves:
        return None
    destination = Path(destination) if destination else results/"curves"
    destination.mkdir(parents=True, exist_ok=True)
    long_rows = [dict(aperture=aperture, boundary=case, **row)
                 for (aperture, case), rows in curves.items() for row in rows]
    atomic_csv(destination/"all_curves_long.csv", ["aperture", "boundary"]+FIELDS, long_rows)
    groups = [
        ("by_boundary", list(CASES), APERTURES,
         lambda group, key: curves.get((key, group), []),
         lambda key: APERTURE_LABELS[key], lambda group: CASES[group]),
        ("by_aperture", APERTURES, list(CASES),
         lambda group, key: curves.get((group, key), []),
         lambda key: CASES[key], lambda group: APERTURE_LABELS[group]),
    ]
    for family, groups_list, keys, get, label, title in groups:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
        for ax, group in zip(axes, groups_list):
            entries = [(label(key), get(group, key)) for key in keys if get(group, key)]
            draw_panel(ax, entries, title(group))
            write_wide(destination/f"{family}_{group}.csv", keys,
                       {key: get(group, key) for key in keys if get(group, key)})
            single, single_ax = plt.subplots(figsize=(6.5, 4.8), layout="constrained")
            draw_panel(single_ax, entries, title(group))
            single.savefig(destination/f"{family}_{group}.png", dpi=160)
            plt.close(single)
        fig.suptitle("Two fixed shots | sqrt(t)-weighted full-time residual | each curve uses its own fixed J0")
        fig.savefig(destination/f"comparison_{family}.png", dpi=160)
        plt.close(fig)
    note = dict(curves_available=len(curves), curves_expected=9,
                complete_grid=len(curves)==9,
                last_accepted_iterations={f"{a}/{b}": rows[-1]["iteration"]
                                          for (a, b), rows in curves.items()},
                normalization="J0 is fixed independently for each aperture/boundary's zero-Rx/Rz model",
                interpretation="J/J0 measures relative reduction within each experiment; not absolute data fit across different datasets",
                export="Exact saved samples; no interpolation, truncation, smoothing or rounding")
    temp = destination/"curve_manifest.json.tmp"
    temp.write_text(json.dumps(note, indent=2), encoding="utf-8")
    os.replace(temp, destination/"curve_manifest.json")
    print(f"Exported {len(curves)}/9 numeric curves: {destination}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT/"results_2shot")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if export_comparisons(args.results, args.output) is None:
        parser.exit(1, "No convergence.csv files found; first run the selected inversions.\n")


if __name__ == "__main__":
    main()
