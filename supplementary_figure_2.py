"""Supplementary Figure S2: Heterogeneous local synaptic kinetics under symmetric structural coupling."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
FIG_OUT = os.path.join(REPO_DIR, "figures")
CACHE_DIR = os.path.join(REPO_DIR, "cache")
os.makedirs(FIG_OUT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import model_core as mc  # noqa: E402
import heterogeneity_sim as hs  # noqa: E402


def compute_or_load():
    cache_path = os.path.join(CACHE_DIR, "figS2_data.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        pa = {k: z[k] for k in z.files}
        for scalar_k in [
            "bench_sub_imcoh", "bench_sub_pdc_asym",
            "bench_sup_imcoh", "bench_sup_bti", "bench_sup_mvar_asym",
        ]:
            if scalar_k in pa:
                pa[scalar_k] = float(pa[scalar_k])
        return pa

    pa = hs.run_heterogeneous_kinetics()
    np.savez_compressed(cache_path, **pa)
    return pa


def plot_figure(pa):
    mc.set_style()
    fig = mc.figure(width="double", height=2.35)
    gs = fig.add_gridspec(1, 3, wspace=0.40)

    tdB = pa["tdB_ms"]

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(tdB, pa["sub_imcoh_an"], "o-", color=mc.C_SYM, ms=3, label="Subcrit analytic")
    ax.plot(tdB, pa["sub_imcoh_sim"], "s--", color=mc.C_MORPH, ms=3, label="Subcrit sim")
    ax.plot(tdB, pa["sup_imcoh"], "^-", color=mc.C_DIR, ms=3, label="Supercrit sim")
    ax.axhline(pa["bench_sub_imcoh"], ls=":", color=mc.C_BASE, lw=0.8, label="Directed bench (sub)")
    ax.set_ylim(-0.015, 0.51)
    ax.set_xlabel("$\\tau_{d,B}$ (ms) ($\\tau_{d,A}=15$ ms)")
    ax.set_ylabel("$|$Imaginary coherency$|$")
    ax.legend(fontsize=4.8, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "a", x=-0.18, y=1.10)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(tdB, pa["sub_pdc_asym"], "o-", color=mc.C_SYM, ms=3, label="Schur analytic (sub)")
    ax.plot(tdB, pa["sub_mvar_asym"], "s--", color=mc.C_MORPH, ms=3, label="MVAR (sub)")
    ax.plot(tdB, pa["sup_mvar_asym"], "^-", color=mc.C_DIR, ms=3, label="MVAR (supercrit)")
    ax.axhline(0.0, ls=":", color=mc.C_BASE, lw=0.5)
    ax.set_xlabel("$\\tau_{d,B}$ (ms) ($\\tau_{d,A}=15$ ms)")
    ax.set_ylabel("gPDC asym. (A$\\to$B $-$ B$\\to$A)")
    ax.legend(fontsize=4.8, loc="best")
    mc.despine(ax)
    mc.panel_label(ax, "b", x=-0.18, y=1.10)

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(tdB, pa["sup_bti"], "o-", color=mc.C_SYM, ms=3, label="Symmetric coupling (heterog.)")
    ax.axhline(pa["bench_sup_bti"], ls="--", color=mc.C_DIR, lw=0.9, label="Directed benchmark (homog.)")
    ax.set_ylim(-0.00015, 0.00425)
    ax.set_xlabel("$\\tau_{d,B}$ (ms) ($\\tau_{d,A}=15$ ms)")
    ax.set_ylabel("Bivariate irreversibility")
    ax.legend(fontsize=4.8, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "c", x=-0.18, y=1.10)

    mc.save_figure(fig, os.path.join(FIG_OUT, "figS2"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    plot_figure(compute_or_load())
