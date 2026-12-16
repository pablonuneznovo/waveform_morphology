"""Supplementary Figure S5: Fast vs intermediate vs slow synapse in coupled perturbations."""

import os
import sys
from math import exp
import numpy as np
import matplotlib.pyplot as plt

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
FIG_OUT = os.path.join(REPO_DIR, "figures")
os.makedirs(FIG_OUT, exist_ok=True)

for p in (REPO_DIR, LIB_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import model_core as mc  # noqa: E402
from supplementary_figure_4 import deterministic_pair_cycle_and_rms  # noqa: E402


def single_node_prc(tdE, P, nph=40, eps=0.05):
    def step1(st):
        RE, RI, xE, yE, xI, yI = st
        uE = mc.c_EE * yE - mc.c_IE * yI - mc.theta_E + P
        uI = mc.c_EI * yE - mc.c_II * yI - mc.theta_I
        SE = 1.0 / (1.0 + exp(-uE / mc.sigma_sig))
        SI = 1.0 / (1.0 + exp(-uI / mc.sigma_sig))
        RE = min(1.0, max(0.0, RE + mc.dt * (-RE + SE) / mc.tau_fast))
        RI = min(1.0, max(0.0, RI + mc.dt * (-RI + SI) / mc.tau_fast))
        xE += mc.dt * (-xE + RE) / mc.tau_r_E
        yE = min(1.0, max(0.0, yE + mc.dt * (-yE + xE) / tdE))
        xI += mc.dt * (-xI + RI) / mc.tau_r_I
        yI += mc.dt * (-yI + xI) / mc.tau_d_I
        return [RE, RI, xE, yE, xI, yI]

    st = [0.5] * 6
    for _ in range(int(round(6.0 / mc.dt))):
        st = step1(st)
    nrec = int(round(1.5 / mc.dt))
    St = np.empty((6, nrec))
    for n in range(nrec):
        st = step1(st)
        St[:, n] = st
    yd = St[3] - St[3].mean()
    up = np.where((yd[:-1] < 0.0) & (yd[1:] >= 0.0))[0]
    c0, c1 = int(up[0]), int(up[1])
    period = c1 - c0
    idx = c0 + np.round(np.linspace(0, period, nph, endpoint=False)).astype(int)

    def last_up(y):
        ym = y - y.mean()
        u = np.where((ym[:-1] < 0.0) & (ym[1:] >= 0.0))[0]
        if u.size == 0:
            return np.nan
        i = int(u[-1])
        return i - ym[i] / (ym[i + 1] - ym[i])

    Z = np.full(nph, np.nan)
    L = 3 * period
    for k, ii in enumerate(idx):
        s0 = list(St[:, ii])
        su, sp = list(s0), list(s0)
        sp[0] = min(1.0, sp[0] + eps)
        yu = np.empty(L)
        yp = np.empty(L)
        for n in range(L):
            su = step1(su)
            sp = step1(sp)
            yu[n] = su[3]
            yp[n] = sp[3]
        ta = last_up(yu)
        tb = last_up(yp)
        if np.isnan(ta) or np.isnan(tb):
            continue
        dT = (tb - ta + period / 2.0) % period - period / 2.0
        Z[k] = 2.0 * np.pi * dT / period / eps
    return Z


def run():
    mc.set_style()
    kappa = mc.KAPPA
    kHalf = kappa / 2.0
    syns = [
        ("fast (15 ms)", 0.015, mc.C_DIR),
        ("mid (25 ms)", 0.025, mc.C_MORPH),
        ("slow (40 ms)", 0.040, mc.C_SYM),
    ]
    nph = 40
    ph40 = np.linspace(0.0, 1.0, nph, endpoint=False)
    phis = np.linspace(0.0, 1.0, 8, endpoint=False)
    targets = np.array([np.nan, -1.0] + list(phis))
    burn = 10.0
    nRep = 30
    T_sim = 80.0
    D = 0.0008
    eps_train = 0.12
    nseg = int(round(4.0 * mc.fs_s))
    ov = nseg // 2

    prcs, det_rms, noisy_lin, noisy_sig = {}, {}, {}, {}
    for label, tdE, _ in syns:
        Ph, _ = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, mc.tau_r_E, tdE, mc.tau_r_I, mc.tau_d_I, 6.0)
        P_prc = Ph + 1.8
        P_pair = Ph + 0.8
        prcs[label] = single_node_prc(tdE, P_prc, nph=nph)
        det_rms[label] = {
            "dir_lin": deterministic_pair_cycle_and_rms(tdE, P_pair, 0.0, kappa, 0, nph=nph),
            "sym_lin": deterministic_pair_cycle_and_rms(tdE, P_pair, kHalf, kHalf, 0, nph=nph),
            "sym_sig": deterministic_pair_cycle_and_rms(tdE, P_pair, kHalf, kHalf, 1, nph=nph),
        }
        for cmode, store, seed_base in [(0, noisy_lin, 3000), (1, noisy_sig, 3500)]:
            store[label] = {}
            info = det_rms[label]["sym_lin" if cmode == 0 else "sym_sig"]
            f_act = 1.0 / (info["period_ms"] * 1e-3)
            deco_lag = max(1, int(round(1.0 / (4.0 * f_act) / mc.dt_s)))
            band = (max(0.5, f_act - 2.0), f_act + 2.0)
            w01 = np.full(targets.size, kHalf)
            w10 = np.full(targets.size, kHalf)
            outA, outB = mc.sim_pair_perturbed_numba(
                nRep, w01, w10, targets, mc.tau_r_E, tdE, mc.tau_r_I, mc.tau_d_I,
                P_pair, D, T_sim, burn, info["mean_y"], info["period_steps"],
                eps_train, cmode, seed_base + int(tdE * 1000) + 50,
            )
            bti = np.empty(targets.size)
            bti_sem = np.empty(targets.size)
            ico = np.empty(targets.size)
            for c in range(targets.size):
                bv = [mc.reversibility_deco(np.vstack([outA[m, c], outB[m, c]]), deco_lag, mode="offdiag") for m in range(nRep)]
                bti[c] = np.mean(bv)
                bti_sem[c] = np.std(bv, ddof=1) / np.sqrt(nRep)
                fw, _, _, abs_ic = mc.pooled_spectra(outA[:, c], outB[:, c], mc.fs_s, nseg, ov)
                fm = (fw >= band[0]) & (fw <= band[1])
                ico[c] = float(abs_ic[fm].mean())
            store[label]["Symmetric"] = dict(bti=bti, bti_sem=bti_sem, ico=ico)

    fig = mc.figure(width="double", height=4.6)
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.48)

    ax = fig.add_subplot(gs[0, 0])
    for label, _, col in syns:
        ax.plot(ph40, prcs[label], "o-", color=col, ms=2.5, label=label)
    ax.axhline(0.0, ls=":", lw=0.5, color=mc.C_BASE)
    ax.set_xlabel("Absolute phase of perturbation")
    ax.set_ylabel("Phase response $Z(\\phi)$")
    ax.legend(fontsize=5.2, loc="upper right")
    mc.despine(ax)
    mc.panel_label(ax, "a", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[0, 1])
    for label, _, col in syns:
        pab = det_rms[label]["dir_lin"]["Pab"]
        ax.plot(ph40, pab / np.nanmax(pab), "o-", color=col, ms=2.5, label=label)
    ax.set_ylim(0, 1.18)
    ax.set_xlabel("Absolute phase of perturbation")
    ax.set_ylabel("Norm. propagated RMS (Dir)")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "b", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[0, 2])
    for short, (label, _, col) in zip(["15 ms", "25 ms", "40 ms"], syns):
        pab_l = det_rms[label]["sym_lin"]["Pab"]
        pab_s = det_rms[label]["sym_sig"]["Pab"]
        ax.plot(ph40, pab_l / np.nanmax(pab_l), "o-", color=col, ms=2.3, label=f"{short} lin")
        ax.plot(ph40, pab_s / np.nanmax(pab_s), "--", color=col, lw=1.0, label=f"{short} sig")
    ax.set_ylim(0, 1.32)
    ax.set_xlabel("Absolute phase of perturbation")
    ax.set_ylabel("Norm. propagated RMS (Sym)")
    ax.legend(fontsize=4.5, loc="upper center", ncol=3, columnspacing=0.6)
    mc.despine(ax)
    mc.panel_label(ax, "c", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 0])
    for label, _, col in syns:
        d = noisy_lin[label]["Symmetric"]
        ax.errorbar(phis, d["bti"][2:], d["bti_sem"][2:], fmt="o-", color=col, ms=3, capsize=2, label=label)
        ax.axhline(d["bti"][0], ls=":", color=col, lw=0.7)
    ax.set_ylim(-0.01, 0.31)
    ax.set_xlabel("Phase of perturbation $\\phi$")
    ax.set_ylabel("Bivariate irreversibility (Sym)")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "d", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 1])
    for label, _, col in syns:
        d = noisy_lin[label]["Symmetric"]
        ax.plot(phis, d["ico"][2:], "o-", color=col, ms=3, label=label)
        ax.axhline(d["ico"][0], ls=":", color=col, lw=0.7)
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel("Phase of perturbation $\\phi$")
    ax.set_ylabel("$|$ImCoh$|$ (Sym, lin)")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "e", x=-0.22, y=1.10)

    ax = fig.add_subplot(gs[1, 2])
    for label, _, col in syns:
        d = noisy_sig[label]["Symmetric"]
        ax.plot(phis, d["ico"][2:], "s--", color=col, ms=3, label=f"{label} (sig)")
        ax.axhline(d["ico"][0], ls=":", color=col, lw=0.7)
    ax.set_ylim(0.0, 0.60)
    ax.set_xlabel("Phase of perturbation $\\phi$")
    ax.set_ylabel("$|$ImCoh$|$ (Sym, sig)")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "f", x=-0.22, y=1.10)

    mc.save_figure(fig, os.path.join(FIG_OUT, "figS5"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    run()
