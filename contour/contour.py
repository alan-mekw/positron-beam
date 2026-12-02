#!/usr/bin/env python3
"""
Styled Doppler-broadening plots from HPGe .Spc spectra:
  1. sw_contour.png    S-W Monte Carlo density map (banded colours, log levels)
  2. line_profile.png  counts vs energy around 511 keV (raw + background-subtracted, log y)
  3. sw_table.csv      S, W and net 511 area for each sample

Optional --bg: a long background run. It is scaled by live time (or by --bg-scale),
put on each sample's energy axis, and subtracted channel by channel BEFORE the usual
linear side-band subtraction (which then only has to remove the small residual).
The background's Poisson noise is included in the Monte Carlo.

Needs positron_efficiency.py and doppler_broadening.py in the SAME folder as this file.

Usage:
  python doppler_plots.py W=Co60-W-163112.Spc Pb=Co60-Pb-max.Spc Cu=Co60-Cu-Combined.Spc \
      --bg combined.Spc --cal calibration.json --outdir .
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.stats import gaussian_kde

from positron_efficiency import analyse, load_cal, fit_peak
from doppler_broadening import edges_of, sw_params, Background

LEVELS = [0, 1, 3, 7, 15, 31, 61, 122, 244, 485, 965, 1919, 3816, 7588, 15088, 30000]
LINE_COLS = [("#1a1a1a", "#7b2a9e"), ("#d9472b", "#1f2fa0"), ("#e8a317", "#0f8a7a"),
             ("#2e7d32", "#c2185b"), ("#6d4c41", "#00838f")]


def set_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold",
                         "axes.labelweight": "bold", "axes.linewidth": 1.8,
                         "xtick.major.width": 1.5, "ytick.major.width": 1.5,
                         "xtick.direction": "out", "ytick.direction": "out"})


# ------------------------------------------------------- background handling --
def bg_on_axis(sample, bg, bg_counts, scale):
    """Background counts per CHANNEL of `sample`, scaled to the sample's live time.

    The background is interpolated (as counts per keV) onto the sample's energy axis,
    because the per-spectrum gain correction makes the two axes differ slightly.
    """
    Es, Eb = sample["E"], bg["E"]
    per_keV = bg_counts / np.gradient(Eb)
    return np.interp(Es, Eb, per_keV) * np.gradient(Es) * scale


def subtracted(sample, bg, bg_counts, scale, sample_counts=None):
    c = sample["counts"] if sample_counts is None else sample_counts
    return c if bg is None else c - bg_on_axis(sample, bg, bg_counts, scale)


def mc_sw(sample, bg, scale, cfg, n, seed=1):
    """Poisson Monte Carlo of (S, W); sample AND background are both re-drawn."""
    rng = np.random.default_rng(seed)
    edges, mu = edges_of(sample["E"]), sample["fits"]["511"]["mu"]
    base = np.clip(sample["counts"], 0, None)
    bbase = None if bg is None else np.clip(bg["counts"], 0, None)
    out = np.empty((n, 2))
    for i in range(n):
        c = rng.poisson(base).astype(float)
        if bg is not None:
            c = subtracted(sample, bg, rng.poisson(bbase).astype(float), scale, c)
        out[i] = sw_params(c, edges, mu, cfg)[:2]
    return out


def net_511_area(sample, bg, scale):
    """Net 511 keV peak area (Gaussian + linear fit) after background subtraction."""
    c = subtracted(sample, bg, None if bg is None else bg["counts"], scale)
    f = fit_peak(sample["E"], c, 511.0, search=10, half_width=25)
    return f["area"], f["err"]


# ------------------------------------------------------------------- plots ----
def sw_contour(mc, outfile, bw):
    allv = np.vstack(list(mc.values()))
    s0, s1 = np.percentile(allv[:, 0], [0.5, 99.5])
    w0, w1 = np.percentile(allv[:, 1], [0.5, 99.5])
    Sg, Wg = np.meshgrid(np.linspace(s0, s1, 500), np.linspace(w0, w1, 500))
    grid = np.vstack([Sg.ravel(), Wg.ravel()])

    def kde(v):                                    # each sample scaled to its own peak
        d = gaussian_kde(v.T, bw_method=bw)(grid).reshape(Sg.shape)
        return d / d.max()

    dens = sum(kde(v) for v in mc.values())
    dens = dens / dens.max() * LEVELS[-1]
    cmap = ListedColormap(plt.get_cmap("magma")(np.linspace(0.0, 0.97, len(LEVELS) - 1)))
    norm = BoundaryNorm(LEVELS, cmap.N)

    fig, ax = plt.subplots(figsize=(7.2, 6))
    cf = ax.contourf(Wg, Sg, dens, levels=LEVELS, cmap=cmap, norm=norm)
    ax.contour(Wg, Sg, dens, levels=LEVELS[6:], colors="white", linewidths=0.4, alpha=0.35)
    ax.set_facecolor("black")
    for lab, v in mc.items():
        ax.annotate(lab, (v[:, 1].mean(), v[:, 0].mean()), color="white", fontsize=14,
                    ha="center", va="center", fontweight="bold")
    ax.set_xlabel("W parameter", fontsize=14)
    ax.set_ylabel("S parameter", fontsize=14)
    ax.tick_params(labelsize=11)
    cb = fig.colorbar(cf, ax=ax, ticks=LEVELS, spacing="uniform", pad=0.03)
    cb.ax.set_yticklabels([str(l) for l in LEVELS])
    cb.ax.tick_params(labelsize=9)
    cb.set_label("Monte Carlo density (scaled)", fontsize=11)
    fig.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def line_profile(res, bg, scale, outfile, lo, hi, rebin):
    fig, ax = plt.subplots(figsize=(7.2, 6))
    first = True
    for i, (lab, r) in enumerate(res.items()):
        raw_col, net_col = LINE_COLS[i % len(LINE_COLS)]
        E, mu = r["E"], r["fits"]["511"]["mu"]
        dE = E[1] - E[0]
        c_net = subtracted(r, bg, None if bg is None else bg["counts"], scale[lab])
        bk = Background(c_net, edges_of(E), mu)           # residual linear background
        m = (E > lo) & (E < hi)
        Em = E[m]
        resid = np.array([bk.integral(x - dE / 2, x + dE / 2) for x in Em])
        n = len(Em) // rebin * rebin
        Er = Em[:n].reshape(-1, rebin).mean(1)
        raw = r["counts"][m][:n].reshape(-1, rebin).sum(1)
        net = (c_net[m][:n] - resid[:n]).reshape(-1, rebin).sum(1)
        ax.semilogy(Er, np.clip(raw, 0.3, None), color=raw_col, lw=1.5,
                    drawstyle="steps-mid", label=f"{lab} raw")
        ax.semilogy(Er, np.clip(net, 0.3, None), color=net_col, lw=1.5,
                    drawstyle="steps-mid", label=f"{lab} background-subtracted")
        if bg is not None and first:                       # background shown once (live-time scaled to 1st sample)
            b = bg_on_axis(r, bg, bg["counts"], scale[lab])[m][:n]
            ax.semilogy(Er, np.clip(b.reshape(-1, rebin).sum(1), 0.3, None), color="0.55", lw=1.2,
                        ls=":", drawstyle="steps-mid", label=f"background ({lab} live time)")
            first = False
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.3, None)
    ax.set_xticks(np.arange(lo, hi + 1, 10))
    ax.set_xlabel("γ-ray Energy (keV)", fontsize=14)
    ax.set_ylabel(f"Counts (per {rebin * dE:.2f} keV)", fontsize=14)
    ax.tick_params(labelsize=11, which="both")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(outfile, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="+", help="Label=path.Spc (one or more)")
    ap.add_argument("--bg", help="background .Spc (optional)")
    ap.add_argument("--bg-scale", type=float, default=None,
                    help="fixed background scale factor (default: sample live / background live)")
    ap.add_argument("--no-contour", nargs="*", default=[], metavar="LABEL",
                    help="samples to leave off the S-W contour (e.g. too few counts)")
    ap.add_argument("--cal", default="calibration.json")
    ap.add_argument("--outdir", default=".")
    ap.add_argument("--n-mc", type=int, default=4000)
    ap.add_argument("--bw", type=float, default=0.35, help="KDE smoothing")
    ap.add_argument("--s-half", type=float, default=1.0)
    ap.add_argument("--w-in", type=float, default=2.5)
    ap.add_argument("--w-out", type=float, default=5.0)
    ap.add_argument("--total", type=float, default=8.0)
    ap.add_argument("--xmin", type=float, default=491)
    ap.add_argument("--xmax", type=float, default=531)
    ap.add_argument("--rebin", type=int, default=4)
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cal = load_cal(a.cal)
    res = {}
    for item in a.samples:
        lab, path = item.split("=", 1)
        res[lab] = analyse(path, cal)
    bg = analyse(a.bg, cal) if a.bg else None
    scale = {lab: (a.bg_scale if a.bg_scale is not None else r["live"] / bg["live"]) if bg else 0.0
             for lab, r in res.items()}
    cfg = dict(s_half=a.s_half, w_in=a.w_in, w_out=a.w_out, total=a.total)

    mc, rows = {}, []
    for lab, r in res.items():
        mc[lab] = mc_sw(r, bg, scale[lab], cfg, a.n_mc)
        area, darea = net_511_area(r, bg, scale[lab])
        rows.append([lab, f"{scale[lab]:.4f}", f"{mc[lab][:, 0].mean():.4f}", f"{mc[lab][:, 0].std():.4f}",
                     f"{mc[lab][:, 1].mean():.4f}", f"{mc[lab][:, 1].std():.4f}",
                     f"{area:.0f}", f"{darea:.0f}", f"{area / r['live'] * 1e3:.2f}"])
    with open(outdir / "sw_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "bg_scale", "S", "S_err", "W", "W_err", "net511_area", "area_err", "net511_mHz"])
        w.writerows(rows)
    for r_ in rows:
        print("  ".join(r_))

    set_style()
    sw_contour({k: v for k, v in mc.items() if k not in a.no_contour}, outdir / "sw_contour.png", a.bw)
    line_profile(res, bg, scale, outdir / "line_profile.png", a.xmin, a.xmax, a.rebin)
    print(f"Saved sw_contour.png, line_profile.png, sw_table.csv to {outdir}")


if __name__ == "__main__":
    main()
