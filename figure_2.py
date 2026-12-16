"""Figure 2: Synaptic kinetics and network organisation modulate irreversibility together."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
ABSTRACTS_DIR = os.path.join(REPO_DIR, "abstracts")
FIG_OUT = os.path.join(REPO_DIR, "figures")
CACHE_DIR = os.path.join(REPO_DIR, "cache")
os.makedirs(FIG_OUT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import network_sim as ns  # noqa: E402


def compute_or_load():
    cache_path = os.path.join(CACHE_DIR, "fig2_data.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}
    data = ns.simulate_network()
    np.savez_compressed(cache_path, **data)
    return data


def plot_figure():
    ns.set_style()
    d = compute_or_load()
    n_rep = d["I1_byN"].shape[1]

    img = plt.imread(os.path.join(ABSTRACTS_DIR, "Figure 3.png"))
    aspect = img.shape[1] / img.shape[0]
    scale = 0.72
    usable_w = ns.FIG_WIDTH["double"] * 0.91
    schem_h = scale * usable_w / aspect
    data_h = 3.50
    total_h = schem_h + data_h + 0.24

    fig = ns.figure(width="double", height=total_h)
    top_margin = 0.04
    bottom_margin = 0.42
    gap = 0.22
    schem_top = 1.0 - top_margin / total_h
    schem_bottom = schem_top - schem_h / total_h
    data_top = schem_bottom - gap / total_h
    data_bottom = bottom_margin / total_h
    inset = 0.91 * (1.0 - scale) / 2.0

    gs_top = fig.add_gridspec(1, 1, left=0.07 + inset, right=0.985 - inset, top=schem_top, bottom=schem_bottom)
    gs_bot = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=data_top, bottom=data_bottom, hspace=0.38, wspace=0.28)

    ax = fig.add_subplot(gs_top[0, 0])
    ax.imshow(img, aspect="equal")
    ax.axis("off")
    ns.panel_label(ax, "a", x=-0.02, y=1.03)

    ax = fig.add_subplot(gs_bot[0, 0])
    N_ramp = ns.n_shade_ramp(ns.NPG_COLORS["teal"], d["N_vec"].size)
    for k, Nn in enumerate(d["N_vec"]):
        rvec = d["R1_byN"][k].mean(0)
        mvec = d["I1_byN"][k].mean(0)
        svec = d["I1_byN"][k].std(0, ddof=1) / np.sqrt(n_rep)
        o = np.argsort(rvec)
        ax.plot(rvec[o], mvec[o], "o-", color=N_ramp[k], ms=3, lw=1.2, label=f"N={int(Nn)}")
        ax.fill_between(
            rvec[o],
            np.maximum((mvec - svec)[o], 1e-6),
            (mvec + svec)[o],
            color=N_ramp[k],
            alpha=0.14,
            lw=0,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.007, 1.0)
    ax.set_xlabel("Network reciprocity $r$")
    ax.set_ylabel("Global irreversibility")
    ax.legend(fontsize=5.4, loc="upper right", title="Network size", title_fontsize=5.4)
    ns.despine(ax)
    ns.panel_label(ax, "b", x=-0.16, y=1.13)

    ax = fig.add_subplot(gs_bot[0, 1])
    Nb_ramp_dir = ns.n_shade_ramp(ns.NPG_COLORS["red"], d["Nb_vec"].size)
    Nb_ramp_sym = ns.n_shade_ramp(ns.NPG_COLORS["navy"], d["Nb_vec"].size)
    for k, Nn in enumerate(d["Nb_vec"]):
        md = d["Idir2_byN"][k].mean(0)
        sd = d["Idir2_byN"][k].std(0, ddof=1) / np.sqrt(n_rep)
        ax.plot(d["rho_vec"], md, "o-", color=Nb_ramp_dir[k], ms=3, lw=1.2, label=f"Directed, N={int(Nn)}")
        ax.fill_between(d["rho_vec"], np.maximum(md - sd, 1e-6), md + sd, color=Nb_ramp_dir[k], alpha=0.14, lw=0)
    for k, Nn in enumerate(d["Nb_vec"]):
        ms = d["Isym2_byN"][k].mean(0)
        ss = d["Isym2_byN"][k].std(0, ddof=1) / np.sqrt(n_rep)
        ax.plot(d["rho_vec"], ms, "s--", color=Nb_ramp_sym[k], ms=3, lw=1.2, label=f"Symmetric, N={int(Nn)}")
        ax.fill_between(d["rho_vec"], np.maximum(ms - ss, 1e-6), ms + ss, color=Nb_ramp_sym[k], alpha=0.14, lw=0)
    ax.axvline(1, ls="--", lw=0.5, color=ns.C_BASE)
    ax.set_yscale("log")
    ax.set_ylim(3e-5, 2.0)
    ax.set_xlabel("Synaptic asymmetry $\\rho=\\tau_d/\\tau_r$")
    ax.set_ylabel("Global irreversibility")
    ax.legend(fontsize=4.7, loc="lower right", ncol=2, columnspacing=0.8, handletextpad=0.4)
    ns.despine(ax)
    ns.panel_label(ax, "c", x=-0.16, y=1.13)

    ax = fig.add_subplot(gs_bot[1, 0])
    dir_mean = d["Idir3"].mean(0)
    dir_sem = d["Idir3"].std(0, ddof=1) / np.sqrt(n_rep)
    sym_mean = d["Isym3"].mean(0)
    sym_sem = d["Isym3"].std(0, ddof=1) / np.sqrt(n_rep)
    ax.errorbar(d["N_vec"], dir_mean, dir_sem, fmt="o-", color=ns.C_DIR, capsize=2, label="Directed")
    ax.errorbar(d["N_vec"], sym_mean, sym_sem, fmt="s-", color=ns.C_SYM, capsize=2, label="Symmetric")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1.2)
    ax.set_xticks(d["N_vec"])
    ax.set_xlabel("Network size $N$")
    ax.set_ylabel("Global irreversibility")
    ax.legend(fontsize=5.4, loc="upper right")
    ns.despine(ax)
    ns.panel_label(ax, "d", x=-0.16, y=1.13)

    ax = fig.add_subplot(gs_bot[1, 1])
    ratio = dir_mean / np.maximum(sym_mean, np.finfo(float).eps)
    rng = np.random.default_rng(2026)
    boot_idx = rng.integers(0, n_rep, size=(5000, n_rep))
    boot_ratio = d["Idir3"][boot_idx].mean(1) / np.maximum(d["Isym3"][boot_idx].mean(1), np.finfo(float).eps)
    ci_lo, ci_hi = np.percentile(boot_ratio, [2.5, 97.5], axis=0)

    ax.fill_between(d["N_vec"], ci_lo, ci_hi, color=ns.C_BASE, alpha=0.16, lw=0, label="95% bootstrap CI")
    ax.plot(d["N_vec"], ratio, "o-", color=ns.C_BASE, ms=3.5, lw=1.2, label="Mean ratio")
    ax.axhline(1, ls="--", lw=0.6, color=ns.C_BASE)
    ax.text(8.2, 1.35, "Equal (1$\\times$)", ha="left", va="bottom", fontsize=5.2, color=ns.C_BASE, alpha=0.85)
    for n_val, r_val, hi_val in zip(d["N_vec"], ratio, ci_hi):
        ax.text(float(n_val), float(hi_val) + 0.55, f"{r_val:.1f}$\\times$", ha="center", va="bottom", fontsize=5.2, color=ns.C_BASE)
    ax.set_ylim(0, max(float(ci_hi.max()) * 1.16, 19.5))
    ax.set_xticks(d["N_vec"])
    ax.set_xlabel("Network size $N$")
    ax.set_ylabel("Directed / symmetric ratio")
    ax.legend(fontsize=5.2, loc="upper right")
    ns.despine(ax)
    ns.panel_label(ax, "e", x=-0.16, y=1.13)

    ns.save_figure(fig, os.path.join(FIG_OUT, "fig2"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    plot_figure()
