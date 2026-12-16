"""Figure 1: Local synaptic kinetics shape single-node waveform geometry and two-node interactions."""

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

import single_and_pair as sp  # noqa: E402


def compute_or_load():
    cache_path = os.path.join(CACHE_DIR, "fig1_data.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        d1 = {k: z[f"d1_{k}"] for k in ["td_ex", "td_sw", "ph", "cyc", "rise", "dec", "rds", "dsk"]}
        dc = {k: z[f"dc_{k}"] for k in [
            "f_vec", "coh_sym", "ic_sym", "coh_dir", "ic_dir", "coh_fast", "ic_fast", "pdc_AB_fast",
            "coh_sf", "ic_sf", "fw", "coh_sd", "ic_sd", "coh_ss", "ic_ss",
            "pdc_AB", "pdc_BA", "pdc_AB_sym", "pdc_BA_sym", "f_mvar",
            "pdc_AB_mvar", "pdc_BA_mvar", "pdc_sym_mvar", "pdc_AB_mvar_fast",
        ]}
        dc["bti"] = {k: z[f"bti_{k}"] for k in ["td_b", "Isym", "Idir", "Isym_sem", "Idir_sem", "Inull"]}
        db = {k: z[f"db_{k}"] for k in ["labels", "X", "Y"]}
        e1 = {k: z[f"e1_{k}"] for k in ["td_ms", "dk_grid", "peak_imcoh", "rdsym_mat"]}
        return d1, dc, db, e1

    d1 = sp.simulate_morphology()
    dc = sp.simulate_connectivity()
    dc["bti"] = sp.simulate_pair_irreversibility()
    db = sp.simulate_frequency_bands()
    e1 = sp.compute_identifiability_grid()

    save_dict = {}
    for k, v in d1.items():
        save_dict[f"d1_{k}"] = v
    for k, v in dc.items():
        if k == "bti":
            for bk, bv in v.items():
                save_dict[f"bti_{bk}"] = bv
        else:
            save_dict[f"dc_{k}"] = v
    for k, v in db.items():
        save_dict[f"db_{k}"] = v
    for k, v in e1.items():
        save_dict[f"e1_{k}"] = v
    np.savez_compressed(cache_path, **save_dict)
    return d1, dc, db, e1


def crop_white(img, thresh=0.98):
    rgb = img[..., :3]
    mask = np.any(rgb < thresh, axis=-1)
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def plot_figure(d1, d, db, e1):
    sp.set_style()
    img1 = crop_white(plt.imread(os.path.join(ABSTRACTS_DIR, "Figure 1.png")))
    img2 = crop_white(plt.imread(os.path.join(ABSTRACTS_DIR, "Figure 2.png")))

    scale = 0.74
    usable_w = sp.FIG_WIDTH["double"] * 0.91
    h_s1 = scale * usable_w / (img1.shape[1] / img1.shape[0])
    h_r1 = 1.02
    h_s2 = scale * usable_w / (img2.shape[1] / img2.shape[0])
    h_r23 = 2.50
    top_pad, bot_pad = 0.04, 0.19
    gap1, gap2, gap3 = 0.26, 0.40, 0.26
    total_h = top_pad + h_s1 + gap1 + h_r1 + gap2 + h_s2 + gap3 + h_r23 + bot_pad

    fig = sp.figure(width="double", height=total_h)
    inset = 0.91 * (1.0 - scale) / 2.0

    y = 1.0 - top_pad / total_h
    gs_s1 = fig.add_gridspec(1, 1, left=0.07 + inset, right=0.985 - inset, top=y, bottom=y - h_s1 / total_h)
    y -= (h_s1 + gap1) / total_h
    gs_r1 = fig.add_gridspec(1, 3, left=0.072, right=0.978, top=y, bottom=y - h_r1 / total_h, wspace=0.35)
    y -= (h_r1 + gap2) / total_h
    gs_s2 = fig.add_gridspec(1, 1, left=0.07 + inset, right=0.985 - inset, top=y, bottom=y - h_s2 / total_h)
    y -= (h_s2 + gap3) / total_h
    gs_r23 = fig.add_gridspec(2, 3, left=0.072, right=0.978, top=y, bottom=bot_pad / total_h, hspace=0.48, wspace=0.35)

    ax = fig.add_subplot(gs_s1[0, 0])
    ax.imshow(img1, aspect="equal")
    ax.axis("off")
    sp.panel_label(ax, "a", x=-0.02, y=1.04)

    ramp = sp.td_ramp(d1["td_ex"].size)
    ax = fig.add_subplot(gs_r1[0, 0])
    for j, td in enumerate(d1["td_ex"]):
        ax.plot(d1["ph"], d1["cyc"][j], lw=1.2, color=ramp[j], label=f"{td * 1000:.0f} ms")
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlabel("Phase within cycle")
    ax.set_ylabel("$y_E$ (normalised)")
    ax.legend(title="$\\tau_d$", loc="upper right", fontsize=4.5, title_fontsize=4.6)
    sp.despine(ax)
    sp.panel_label(ax, "b", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r1[0, 1])
    td_ms = d1["td_sw"] * 1000.0
    ax.plot(td_ms, d1["rise"], "o-", color=sp.C_DIR, ms=3.0, label="Rise")
    ax.plot(td_ms, d1["dec"], "s-", color=sp.C_SYM, ms=3.0, label="Decay")
    ax.set_ylim(92, 158)
    ax.set_xlabel("$\\tau_d$ (ms)")
    ax.set_ylabel("Measured time (ms)")
    ax.legend(loc="upper right", fontsize=4.8)
    sp.despine(ax)
    sp.panel_label(ax, "c", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r1[0, 2])
    ax.plot(td_ms, d1["rds"], "o-", color=sp.C_MORPH, ms=3.0)
    ax.axhline(0.5, ls="--", lw=0.5, color=sp.C_BASE)
    ax.set_ylim(0.425, 0.506)
    ax.set_xlabel("$\\tau_d$ (ms)")
    ax.set_ylabel("Rise-decay symmetry")
    sp.despine(ax)
    sp.panel_label(ax, "d", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_s2[0, 0])
    ax.imshow(img2, aspect="equal")
    ax.axis("off")
    sp.panel_label(ax, "e", x=-0.02, y=1.04)

    fw = d["fw"]
    fmw = fw <= 20
    ax = fig.add_subplot(gs_r23[0, 0])
    ax.plot(d["f_vec"], d["coh_dir"], ls="--", lw=1.3, color=sp.C_DIR, label="Th, dir (35)")
    ax.plot(fw[fmw], sp.smooth(d["coh_sd"])[fmw], ls="-", lw=0.8, color=sp.C_DIR, alpha=0.85, label="Sim, dir (35)")
    ax.plot(d["f_vec"], d["coh_fast"], ls="--", lw=1.3, color=sp.C_FAST, label="Th, dir (15)")
    ax.plot(fw[fmw], sp.smooth(d["coh_sf"])[fmw], ls="-", lw=0.8, color=sp.C_FAST, alpha=0.85, label="Sim, dir (15)")
    ax.plot(d["f_vec"], d["coh_sym"], ls="--", lw=1.3, color=sp.C_SYM, label="Th, sym")
    ax.plot(fw[fmw], sp.smooth(d["coh_ss"])[fmw], ls="-", lw=0.8, color=sp.C_SYM, alpha=0.85, label="Sim, sym")
    ax.set_xlim(0, 20)
    coh_top = max(0.13, float(d["coh_dir"][d["f_vec"] <= 20].max()), float(d["coh_fast"][d["f_vec"] <= 20].max()),
                  float(sp.smooth(d["coh_sd"])[fmw].max()), float(sp.smooth(d["coh_sf"])[fmw].max()))
    ax.set_ylim(0, coh_top * 1.24)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Coherence")
    ax.legend(loc="upper right", fontsize=3.9, ncol=2, columnspacing=0.6, handlelength=1.4)
    sp.despine(ax)
    sp.panel_label(ax, "f", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r23[0, 1])
    ax.plot(d["f_vec"], d["ic_dir"], ls="--", lw=1.3, color=sp.C_DIR, label="Th, dir (35)")
    ax.plot(fw[fmw], sp.smooth(d["ic_sd"])[fmw], ls="-", lw=0.8, color=sp.C_DIR, alpha=0.85, label="Sim, dir (35)")
    ax.plot(d["f_vec"], d["ic_fast"], ls="--", lw=1.3, color=sp.C_FAST, label="Th, dir (15)")
    ax.plot(fw[fmw], sp.smooth(d["ic_sf"])[fmw], ls="-", lw=0.8, color=sp.C_FAST, alpha=0.85, label="Sim, dir (15)")
    ax.plot(d["f_vec"], d["ic_sym"], ls="--", lw=1.3, color=sp.C_SYM, label="Th, sym")
    ax.plot(fw[fmw], sp.smooth(d["ic_ss"])[fmw], ls="-", lw=0.8, color=sp.C_SYM, alpha=0.85, label="Sim, sym")
    ax.axhline(0.0, ls=":", lw=0.5, color=sp.C_BASE)
    ax.set_xlim(0, 20)
    ic_top = max(0.105, float(d["ic_dir"][d["f_vec"] <= 20].max()), float(d["ic_fast"][d["f_vec"] <= 20].max()),
                 float(sp.smooth(d["ic_sd"])[fmw].max()), float(sp.smooth(d["ic_sf"])[fmw].max()))
    ic_bot = min(-0.032, float(sp.smooth(d["ic_sf"])[fmw].min()) * 1.15)
    ax.set_ylim(ic_bot, ic_top * 1.25)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Imaginary coherency")
    ax.legend(loc="upper right", fontsize=3.9, ncol=2, columnspacing=0.6, handlelength=1.4)
    sp.despine(ax)
    sp.panel_label(ax, "g", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r23[0, 2])
    ax.plot(d["f_vec"], d["pdc_AB"], ls="--", lw=1.3, color=sp.C_DIR, label="Th A$\\rightarrow$B (35)")
    ax.plot(d["f_vec"], d["pdc_AB_fast"], ls="--", lw=1.3, color=sp.C_FAST, label="Th A$\\rightarrow$B (15)")
    ax.plot(d["f_vec"], d["pdc_BA"], ":", color=sp.C_BASE, lw=1.1, label="Th B$\\rightarrow$A")
    ax.plot(d["f_vec"], d["pdc_AB_sym"], ls="--", lw=1.3, color=sp.C_SYM, label="Th sym")
    ax.plot(d["f_mvar"], d["pdc_AB_mvar"], ls="-", lw=0.85, color=sp.C_DIR, alpha=0.85, label="MV A$\\rightarrow$B (35)")
    ax.plot(d["f_mvar"], d["pdc_AB_mvar_fast"], ls="-", lw=0.85, color=sp.C_FAST, alpha=0.85, label="MV A$\\rightarrow$B (15)")
    ax.plot(d["f_mvar"], d["pdc_BA_mvar"], ls="-", lw=0.85, color=sp.C_BASE, alpha=0.85, label="MV B$\\rightarrow$A")
    ax.plot(d["f_mvar"], d["pdc_sym_mvar"], ls="-", lw=0.85, color=sp.C_SYM, alpha=0.85, label="MV sym")
    ax.set_xlim(0, 20)
    pdc_top = max(float(d["pdc_AB"][d["f_vec"] <= 20].max()), float(d["pdc_AB_fast"][d["f_vec"] <= 20].max()),
                  float(d["pdc_AB_mvar"].max()), float(d["pdc_AB_mvar_fast"].max()))
    ax.set_ylim(-0.0005, pdc_top * 1.28)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Squared gPDC")
    ax.legend(loc="upper right", fontsize=3.7, ncol=2, columnspacing=0.5, handlelength=1.4)
    sp.despine(ax)
    sp.panel_label(ax, "h", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r23[1, 0])
    cols = sp.NPG_PALETTE[:4]
    for lbl, xs, ys, col in zip(db["labels"], db["X"], db["Y"], cols):
        ax.plot(xs, ys, "o-", color=col, markersize=3.0, label=str(lbl))
    ax.set_ylim(0.105, 0.220)
    ax.set_xlabel("$\\omega\\,\\tau_d$")
    ax.set_ylabel("Derivative skewness")
    ax.legend(title="band", loc="upper right", fontsize=4.6, title_fontsize=4.6)
    sp.despine(ax)
    sp.panel_label(ax, "i", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r23[1, 1])
    d4 = d["bti"]
    ax.plot(d4["td_b"] * 1000.0, d4["Inull"], ":", color=sp.C_BASE, lw=1.2, label="surrogate null (95th pct)")
    ax.errorbar(d4["td_b"] * 1000.0, d4["Idir"], yerr=d4["Idir_sem"], fmt="o-", capsize=2, ms=3.2, color=sp.C_DIR, label="Directed A$\\rightarrow$B")
    ax.errorbar(d4["td_b"] * 1000.0, d4["Isym"], yerr=d4["Isym_sem"], fmt="s-", capsize=2, ms=3.2, color=sp.C_SYM, label="Symmetric")
    ax.axhline(0.0, ls=":", lw=0.5, color=sp.C_BASE)
    ymax = max((d4["Idir"] + d4["Idir_sem"]).max(), (d4["Isym"] + d4["Isym_sem"]).max(), d4["Inull"].max())
    ax.set_ylim(-0.06, ymax * 1.28)
    ax.set_xlabel("$\\tau_d$ (ms)")
    ax.set_ylabel("Bivariate irreversibility")
    ax.legend(loc="upper left", fontsize=4.6)
    sp.despine(ax)
    sp.panel_label(ax, "j", x=-0.16, y=1.19)

    ax = fig.add_subplot(gs_r23[1, 2])
    td_e = np.array(e1["td_ms"])
    dk_e = np.array(e1["dk_grid"])
    Z_im = np.array(e1["peak_imcoh"])
    Z_rd = np.array(e1["rdsym_mat"])
    TD, DK = np.meshgrid(td_e, dk_e)
    pcm = ax.pcolormesh(TD, DK, Z_im, shading="gouraud", cmap="magma")
    cb = fig.colorbar(pcm, ax=ax, fraction=0.048, pad=0.025)
    cb.set_label("Peak $|\\mathrm{ImCoh}|$", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.5)

    cs_c = ax.contour(TD, DK, Z_im, levels=[0.01, 0.03, 0.05, 0.07], colors="white", linewidths=0.85, linestyles="-")
    ax.clabel(cs_c, inline=True, fontsize=4.8, fmt="%.2f")
    cs_w = ax.contour(TD, DK, Z_rd, levels=np.linspace(0.495, 0.530, 5), colors="#4DBBD5", linewidths=0.85, linestyles="--")
    ax.clabel(cs_w, inline=True, fontsize=4.5, fmt="%.3f")

    ax.set_xlabel("$\\tau_{d,E}$ (ms)")
    ax.set_ylabel("Coupling asym. $\\Delta\\kappa / \\kappa$")
    sp.panel_label(ax, "k", x=-0.16, y=1.19)

    sp.save_figure(fig, os.path.join(FIG_OUT, "fig1"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    d1, dc, db, e1 = compute_or_load()
    plot_figure(d1, dc, db, e1)
