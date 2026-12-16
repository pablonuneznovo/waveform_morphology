"""Figure 4: Local synaptic slowing reorganises large-scale interactions on a fixed human connectome."""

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

import connectome_sim as cs  # noqa: E402
import model_core as mc  # noqa: E402


def plot_five_panel(W, base, glob, reg):
    mc.set_style()
    fig = mc.figure(width="double", height=4.35)
    gs_top = fig.add_gridspec(1, 3, left=0.065, right=0.96, top=0.92, bottom=0.53, wspace=0.42)
    gs_bot = fig.add_gridspec(1, 2, left=0.08, right=0.97, top=0.41, bottom=0.09, wspace=0.45)

    N = W.shape[0]
    ant_mask, post_mask = cs.anterior_posterior_masks(N)

    ax = fig.add_subplot(gs_top[0, 0])
    im0 = ax.imshow(W, cmap="viridis", aspect="equal")
    for bnd in (15.5, 73.5):
        ax.axhline(bnd, color="white", ls="--", lw=0.7)
        ax.axvline(bnd, color="white", ls="--", lw=0.7)
    ax.axhline(44.5, color="white", ls=":", lw=0.5, alpha=0.7)
    ax.axvline(44.5, color="white", ls=":", lw=0.5, alpha=0.7)
    ax.text(7.5, 7.5, "L Ant", color="white", fontsize=5.6, fontweight="bold", ha="center", va="center")
    ax.text(44.5, 44.5, "Post", color="white", fontsize=6.0, fontweight="bold", ha="center", va="center")
    ax.text(81.5, 81.5, "R Ant", color="white", fontsize=5.6, fontweight="bold", ha="center", va="center")
    cb0 = fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.025)
    cb0.set_label("SC weight $W_{ij}$", fontsize=6.2)
    cb0.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("AAL90 region")
    ax.set_ylabel("AAL90 region")
    ax.set_title("Fixed symmetric SC", fontsize=7.5, pad=7)
    mc.panel_label(ax, "a", x=-0.18, y=1.13)

    d_aic_glob = glob["aic_pool"] - base["aic_pool"]
    d_aic_reg = reg["aic_pool"] - base["aic_pool"]
    vmax = float(max(np.percentile(np.abs(d_aic_glob), 99), np.percentile(np.abs(d_aic_reg), 99)))

    ax = fig.add_subplot(gs_top[0, 1])
    im1 = ax.imshow(d_aic_glob, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.025)
    cb1.set_label("$\\Delta |\\mathrm{ImCoh}|$", fontsize=6.2)
    cb1.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("AAL90 region")
    ax.set_ylabel("AAL90 region")
    ax.set_title("Global slowing $-$ Baseline", fontsize=7.5, pad=7)
    mc.panel_label(ax, "b", x=-0.18, y=1.13)

    ax = fig.add_subplot(gs_top[0, 2])
    im2 = ax.imshow(d_aic_reg, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    for bnd in (15.5, 73.5):
        ax.axhline(bnd, color="k", ls=":", lw=0.6)
        ax.axvline(bnd, color="k", ls=":", lw=0.6)
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.025)
    cb2.set_label("$\\Delta |\\mathrm{ImCoh}|$", fontsize=6.2)
    cb2.ax.tick_params(labelsize=5.4)
    ax.set_xlabel("AAL90 region")
    ax.set_ylabel("AAL90 region")
    ax.set_title("Anterior slowing $-$ Baseline", fontsize=7.5, pad=7)
    mc.panel_label(ax, "c", x=-0.18, y=1.13)

    ax = fig.add_subplot(gs_bot[0, 0])
    states = ["Baseline", "Global slow", "Anterior slow"]
    x = np.arange(3)
    bw = 0.24
    coh_m = [base["coh_conn_mean"], glob["coh_conn_mean"], reg["coh_conn_mean"]]
    coh_e = [base["coh_conn_sem"], glob["coh_conn_sem"], reg["coh_conn_sem"]]
    aic_m = [base["aic_conn_mean"], glob["aic_conn_mean"], reg["aic_conn_mean"]]
    aic_e = [base["aic_conn_sem"], glob["aic_conn_sem"], reg["aic_conn_sem"]]
    bti_m = [base["bti_conn_mean"], glob["bti_conn_mean"], reg["bti_conn_mean"]]
    bti_e = [base["bti_conn_sem"], glob["bti_conn_sem"], reg["bti_conn_sem"]]

    ax.bar(x - bw, coh_m, bw, yerr=coh_e, capsize=2, color=mc.C_SYM, label="Coherence")
    ax.bar(x, aic_m, bw, yerr=aic_e, capsize=2, color=mc.C_MORPH, label="$|\\mathrm{ImCoh}|$")
    ax2 = ax.twinx()
    ax2.bar(x + bw, bti_m, bw, yerr=bti_e, capsize=2, color=mc.C_DIR, label="Global irrev. (right)")
    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=6.5)
    ax.set_ylabel("Mean connected FC")
    ax2.set_ylabel("Global irreversibility", color=mc.C_DIR)
    ax2.tick_params(axis="y", labelcolor=mc.C_DIR, labelsize=6.5)
    ax.set_ylim(0, max(coh_m) * 1.48)
    ax2.set_ylim(0, max(bti_m) * 1.48)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.2, ncol=1)
    mc.despine(ax, which=("top",))
    ax2.spines["top"].set_visible(False)
    mc.panel_label(ax, "d", x=-0.12, y=1.14)

    ax = fig.add_subplot(gs_bot[0, 1])
    aa_idx = np.ix_(ant_mask, ant_mask)
    ap_idx = np.ix_(ant_mask, post_mask)
    pp_idx = np.ix_(post_mask, post_mask)
    m_aa = np.triu(W[aa_idx] > 0, k=1)
    m_ap = W[ap_idx] > 0
    m_pp = np.triu(W[pp_idx] > 0, k=1)
    sub_names = ["Ant–Ant", "Ant–Post", "Post–Post"]
    xs = np.arange(3)
    bw_s = 0.24
    ymax_e = 0.0
    for idx_st, (st_lbl, st_d, col_s) in enumerate([
        ("Baseline", base, mc.C_BASE),
        ("Global slow", glob, mc.C_SYM),
        ("Anterior slow", reg, mc.C_DIR),
    ]):
        means = [
            float(st_d["aic_pool"][aa_idx][m_aa].mean()),
            float(st_d["aic_pool"][ap_idx][m_ap].mean()),
            float(st_d["aic_pool"][pp_idx][m_pp].mean()),
        ]
        n_r = st_d["aic_rep"].shape[0]
        sems = [
            float(st_d["aic_rep"][:, ant_mask, :][:, :, ant_mask][:, m_aa].mean(axis=1).std(ddof=1) / np.sqrt(n_r)),
            float(st_d["aic_rep"][:, ant_mask, :][:, :, post_mask][:, m_ap].mean(axis=1).std(ddof=1) / np.sqrt(n_r)),
            float(st_d["aic_rep"][:, post_mask, :][:, :, post_mask][:, m_pp].mean(axis=1).std(ddof=1) / np.sqrt(n_r)),
        ]
        ymax_e = max(ymax_e, max(m + s for m, s in zip(means, sems)))
        ax.bar(xs + (idx_st - 1) * bw_s, means, bw_s, yerr=sems, capsize=2, color=col_s, label=st_lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels(sub_names, fontsize=6.5)
    ax.set_ylabel("Subnetwork $|\\mathrm{ImCoh}|$")
    ax.set_ylim(0, ymax_e * 1.45)
    ax.legend(loc="upper right", fontsize=5.2, ncol=1)
    ax.set_title("Subnetwork FC shift ($W$ fixed)", fontsize=7.5, pad=7)
    mc.despine(ax)
    mc.panel_label(ax, "e", x=-0.12, y=1.14)

    mc.save_figure(fig, os.path.join(FIG_OUT, "fig4"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


def main():
    cache_path = os.path.join(CACHE_DIR, "fig4_data.npz")
    W, _ = cs.load_aal90_connectome(mc.KAPPA)
    N = W.shape[0]
    ant_mask, _ = cs.anterior_posterior_masks(N)
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        base = z["base"].item()
        glob = z["glob"].item()
        reg = z["reg"].item()
    else:
        tdI_base = np.full(N, 0.025)
        tdI_glob = np.full(N, 0.045)
        tdI_reg = np.full(N, 0.025)
        tdI_reg[ant_mask] = 0.045
        base = cs.run_condition("Baseline", W, tdI_base, seed=6100)
        glob = cs.run_condition("GlobalSlow", W, tdI_glob, seed=6200)
        reg = cs.run_condition("RegionalSlow", W, tdI_reg, seed=6300)
        np.savez_compressed(cache_path, base=base, glob=glob, reg=reg)

    plot_five_panel(W, base, glob, reg)


if __name__ == "__main__":
    main()
