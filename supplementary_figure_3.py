"""Supplementary Figure S3: Estimated gPDC across autoregressive model orders p=2..150."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
FIG_OUT = os.path.join(REPO_DIR, "figures")
os.makedirs(FIG_OUT, exist_ok=True)

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import single_and_pair as M  # noqa: E402
import var_helpers as vh  # noqa: E402


def main():
    M.set_style()
    kappa = 0.50
    kHalf = kappa / 2.0
    P_val = M.P_hopf - 0.30
    _, _, gEv, gIv = M.fp_newton(P_val)
    M_ens = 30
    T_c = 80.0
    D_c = 0.0008
    ds = 20
    dt_s = M.dt * ds

    yAd, yBd = M.sim_two_dir_ens(M_ens, M.tau_r_E, M.tau_d_E, M.tau_r_I, M.tau_d_I, P_val, 0, kappa, T_c, D_c, burn_in=10.0, seed=5101)
    yAs, yBs = M.sim_two_dir_ens(M_ens, M.tau_r_E, M.tau_d_E, M.tau_r_I, M.tau_d_I, P_val, kHalf, kHalf, T_c, D_c, burn_in=10.0, seed=5201)

    orders = [2, 5, 10, 20, 40, 80, 150]
    band = (2.0, 8.0)
    configs = [("Directed", yAd, yBd, M.C_DIR), ("Symmetric", yAs, yBs, M.C_SYM)]
    pdc_AB_o = {lab: np.full((len(orders), M_ens), np.nan) for lab, *_ in configs}
    pdc_BA_o = {lab: np.full((len(orders), M_ens), np.nan) for lab, *_ in configs}

    for lab, yA, yB, _ in configs:
        for oi, p in enumerate(orders):
            for m in range(M_ens):
                X = np.vstack([yA[m, ::ds], yB[m, ::ds]])
                X = X - X.mean(axis=1, keepdims=True)
                try:
                    Aks, Sigma = vh.fit_var(X, p)
                except np.linalg.LinAlgError:
                    continue
                pdc_AB_o[lab][oi, m] = vh.band_pdc(Aks, Sigma, dt_s, band, i_src=0, i_tgt=1)
                pdc_BA_o[lab][oi, m] = vh.band_pdc(Aks, Sigma, dt_s, band, i_src=1, i_tgt=0)

    fb = np.linspace(band[0], band[1], 40)
    schur_band_dir = float(np.mean([M.pdc2(2 * np.pi * f, M.tau_r_E, M.tau_d_E, gEv, 0, kappa, gI=gIv)[0] for f in fb]))
    schur_band_sym = float(np.mean([M.pdc2(2 * np.pi * f, M.tau_r_E, M.tau_d_E, gEv, kHalf, kHalf, gI=gIv)[0] for f in fb]))

    fig = M.figure(width="onehalf", height=2.55)
    ax = fig.add_subplot(111)
    ymax = 0.0
    for lab, *_, c in configs:
        mAB = np.nanmean(pdc_AB_o[lab], axis=1)
        sAB = np.nanstd(pdc_AB_o[lab], axis=1)
        mBA = np.nanmean(pdc_BA_o[lab], axis=1)
        sBA = np.nanstd(pdc_BA_o[lab], axis=1)
        ax.errorbar(orders, mAB, sAB, fmt="o-", color=c, capsize=2, ms=3.5, label=f"{lab}, A$\\rightarrow$B")
        ax.errorbar(orders, mBA, sBA, fmt="s--", color=c, capsize=2, ms=3.5, mfc="none", label=f"{lab}, B$\\rightarrow$A")
        ymax = max(ymax, float(np.nanmax(mAB + sAB)), float(np.nanmax(mBA + sBA)))
    ax.axhline(schur_band_dir, ls=":", color=M.C_DIR, lw=1.0, label="Analytic Dir A$\\rightarrow$B")
    ax.axhline(schur_band_sym, ls=":", color=M.C_SYM, lw=1.0, label="Analytic Sym")
    ax.set_xscale("log")
    ax.set_ylim(0, ymax * 1.28)
    ax.set_xlabel("VAR model order $p$")
    ax.set_ylabel(f"Band-mean gPDC$^2$ ({band[0]:.0f}-{band[1]:.0f} Hz)")
    ax.legend(fontsize=5.2, loc="upper left", ncol=2, columnspacing=0.9)
    M.despine(ax)
    M.save_figure(fig, os.path.join(FIG_OUT, "figS3"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
