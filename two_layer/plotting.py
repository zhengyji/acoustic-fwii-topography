"""Grayscale, full-domain, equal x/z aspect figures (no interface-line overlays)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from experiment import CASES, physical_fields, source_positions, receiver_mask, aperture_tag


def field_plot(ax, a, c, title, lo=None, hi=None):
    im = ax.imshow(a, extent=(0, c["xmax_m"], c["zmax_m"], 0), origin="upper", cmap="gray",
                   vmin=lo, vmax=hi, aspect="equal", interpolation="nearest")
    ax.set(title=title, xlabel="x (m)", ylabel="z (m)")
    return im


def model_preview(c, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    x, z, vp, rho, interface = physical_fields(c)
    np.savez_compressed(directory/"physical_model.npz", x_m=x, z_m=z, vp_mps=vp,
                        density_kgm3=rho, interface_depth_m=interface)
    nshots = 2
    for aperture in c["apertures"]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 6.5), layout="constrained")
        _, sx = source_positions(c, nshots)
        rx = np.arange(0, c["xmax_m"]+c["receiver_spacing_m"]*.1, c["receiver_spacing_m"])
        masks = receiver_mask(c, aperture, sx)
        for ax, case in zip(axes, CASES):
            field_plot(ax, rho, c, CASES[case], c["upper_density_kgm3"], c["lower_density_kgm3"])
            if case != "absorbing":
                surface = c["surface_mean_depth_m"]-(c["sine_amplitude_m"] if case == "sine" else 0)*np.cos(
                    2*np.pi*(x-c["sine_center_m"])/c["sine_wavelength_m"])
                ax.fill_between(x, 0, surface, color="white")
                ax.plot(x, surface, color="black", lw=.9)
            else:
                ax.axhspan(0, c["surface_mean_depth_m"], color=".75", alpha=.7)
                ax.text(c["xmax_m"]/2, c["surface_mean_depth_m"]/2, "Top CPML", ha="center", fontsize=9)
            ax.scatter(rx, np.full_like(rx, c["receiver_depth_m"]), s=3, c=".8", zorder=3)
            for index, (mask, shade, marker) in enumerate(zip(masks, (".1", ".4"), ("o", "x"))):
                ax.scatter(rx[mask], np.full(mask.sum(), c["receiver_depth_m"]),
                           s=8, c=shade, marker=marker, zorder=4,
                           label=f"S{index+1}: {mask.sum()} receivers")
            ax.scatter(sx, np.full_like(sx, c["source_depth_m"]), marker="*", s=85, c="black",
                       edgecolors="white", linewidths=.7, zorder=4)
            ax.legend(loc="lower right", fontsize=8)
        ranges = "; ".join(f"S{i+1}: {rx[m][0]:g}-{rx[m][-1]:g} m" for i, m in enumerate(masks))
        fig.suptitle(f"2 independent shots at x=750/1250 m | {aperture_tag(aperture)} | {ranges}\n"
                     f"{c['fpeak_hz']:g} Hz | identical acquisition in all cases\n"
                     f"Vp = {c['upper_vp_mps']:g}/{c['lower_vp_mps']:g} m/s; "
                     f"density = {c['upper_density_kgm3']:g}/{c['lower_density_kgm3']:g} kg/m³; equal x/z scale")
        fig.savefig(directory/f"acquisition_2shot_{aperture_tag(aperture)}.png", dpi=150)
        plt.close(fig)


def truth_plot(problem, directory):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), layout="constrained")
    arrays = [problem.vp, problem.rho, problem.true_rx[problem.ps], problem.true_rz[problem.ps]]
    titles = ["Exact fixed Vp (m/s)", "Density used for observed data (kg/m³)", "True Rx (1/m)", "True Rz (1/m)"]
    rclip = max(np.max(abs(arrays[2])), np.max(abs(arrays[3])))
    for i, (ax, a, title) in enumerate(zip(axes.flat, arrays, titles)):
        im = field_plot(ax, a, problem.config, title, -rclip if i>1 else None, rclip if i>1 else None)
        fig.colorbar(im, ax=ax, shrink=.8)
    fig.savefig(Path(directory)/"true_model.png", dpi=150)
    plt.close(fig)


def reconstruction(problem, rx, rz, iteration, loss, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), layout="constrained")
    clip = problem.config["display_clip_inv_m"]
    for ax, a, title in zip(axes, (rx, rz), ("Recovered Rx", "Recovered Rz")):
        im = field_plot(ax, a, problem.config, title, -clip, clip)
    fig.colorbar(im, ax=axes, shrink=.75, label="1/m (fixed display clipping only)")
    fig.suptitle(f"{CASES[problem.case]} | 2 shots | {aperture_tag(problem.aperture)} | iteration {iteration} | J/J0 = {loss:.6f}\n"
                 f"Exact Vp fixed; zero initial Rx/Rz; residual weighting: {problem.objective.kind}; no regularization")
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def gathers(problem, observed, synthetic, destination, weighted=False):
    c = problem.config
    obs, syn = observed, synthetic
    if weighted:
        obs, syn = problem.objective.apply(obs), problem.objective.apply(syn)
    selected = np.concatenate([obs[i][:, mask].ravel()
                               for i, mask in enumerate(problem.used_receiver_mask)])
    clip = max(float(np.percentile(abs(selected), 99.5)), 1e-15)
    fig, axes = plt.subplots(2, 3, figsize=(9.3, 10), layout="constrained", sharey=True)
    titles = ("W observed", "W synthetic", "W (observed - synthetic)") if weighted else ("Observed", "Synthetic", "Observed - synthetic")
    for index, mask in enumerate(problem.used_receiver_mask):
        receivers = problem.receiver_x[mask]
        for ax, a, title in zip(axes[index], (obs[index], syn[index], obs[index]-syn[index]), titles):
            im = ax.imshow(a[:, mask], extent=(receivers[0], receivers[-1],
                           (a.shape[0]-1)*problem.grid.dt, 0), cmap="gray", vmin=-clip, vmax=clip,
                           aspect="auto", interpolation="nearest")
            ax.set(title=title, xlabel="Receiver x (m)")
        axes[index, 0].set_ylabel(f"Shot {index+1}: x={problem.source_x[index]:g} m\nTime (s)")
    fig.colorbar(im, ax=axes, shrink=.75, label=("Weighted" if weighted else "Raw")+" pressure (same scale within figure)")
    fig.suptitle(f"{CASES[problem.case]} | both shots | {aperture_tag(problem.aperture)} | {c['fpeak_hz']:g} Hz\n"
                 f"{'Weighted' if weighted else 'Raw'} data shown; inversion residual weighting: {problem.objective.kind}; no mute or AGC")
    fig.savefig(destination, dpi=130)
    plt.close(fig)


def loss_curve(history, destination):
    fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
    ax.plot([r["iteration"] for r in history], [r["objective_ratio"] for r in history], c="black")
    ax.set(xlabel="Accepted iteration", ylabel="Weighted J / weighted J0", title="Two-shot, selected-aperture, full-time objective")
    ax.grid(alpha=.2)
    fig.savefig(destination, dpi=130)
    plt.close(fig)
