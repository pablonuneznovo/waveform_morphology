"""Supplementary Figure S4: Biophysical sigmoid coupling vs linearised coupling equivalence."""

import os
import sys
from math import exp
import numpy as np
import matplotlib.pyplot as plt

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
FIG_OUT = os.path.join(REPO_DIR, "figures")
os.makedirs(FIG_OUT, exist_ok=True)

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import model_core as mc  # noqa: E402


def deterministic_pair_cycle_and_rms(tdE, P, kAB, kBA, coupling_mode, nph=40, eps=0.05):
    yA, _ = mc.sim_pair_numba(
        1, mc.tau_r_E, tdE, mc.tau_r_E, tdE, mc.tau_r_I, mc.tau_d_I,
        P, P, kAB, kBA, 4.0, 8.0, 0.0, 0, 0, coupling_mode, 1, ds_out=1,
    )
    ya = yA[0]
    amp = float(np.ptp(ya))
    thr = float(ya.mean())

    def dt_step(v):
        return mc.dt * v

    def step_pair(st):
        REa, RIa, xEa, yEa, xIa, yIa, REb, RIb, xEb, yEb, xIb, yIb = st
        if coupling_mode == 1:
            uEa = mc.c_EE * yEa - mc.c_IE * yIa - mc.theta_E + P + kAB * yEb
            uEb = mc.c_EE * yEb - mc.c_IE * yIb - mc.theta_E + P + kBA * yEa
            cA = cB = 0.0
        else:
            uEa = mc.c_EE * yEa - mc.c_IE * yIa - mc.theta_E + P
            uEb = mc.c_EE * yEb - mc.c_IE * yIb - mc.theta_E + P
            sEa_t = 1.0 / (1.0 + exp(-uEa / mc.sigma_sig))
            sEb_t = 1.0 / (1.0 + exp(-uEb / mc.sigma_sig))
            cA = kAB * (sEa_t * (1.0 - sEa_t) / mc.sigma_sig) * yEb / mc.tau_fast
            cB = kBA * (sEb_t * (1.0 - sEb_t) / mc.sigma_sig) * yEa / mc.tau_fast
        uIa = mc.c_EI * yEa - mc.c_II * yIa - mc.theta_I
        uIb = mc.c_EI * yEb - mc.c_II * yIb - mc.theta_I
        sEa = 1.0 / (1.0 + exp(-uEa / mc.sigma_sig))
        sIa = 1.0 / (1.0 + exp(-uIa / mc.sigma_sig))
        sEb = 1.0 / (1.0 + exp(-uEb / mc.sigma_sig))
        sIb = 1.0 / (1.0 + exp(-uIb / mc.sigma_sig))
        REa = min(1.0, max(0.0, REa + mc.dt * ((-REa + sEa) / mc.tau_fast + cA)))
        RIa = min(1.0, max(0.0, RIa + dt_step((-RIa + sIa) / mc.tau_fast)))
        xEa += mc.dt * (-xEa + REa) / mc.tau_r_E
        yEa = min(1.0, max(0.0, yEa + mc.dt * (-yEa + xEa) / tdE))
        xIa += mc.dt * (-xIa + RIa) / mc.tau_r_I
        yIa += mc.dt * (-yIa + xIa) / mc.tau_d_I
        REb = min(1.0, max(0.0, REb + mc.dt * ((-REb + sEb) / mc.tau_fast + cB)))
        RIb = min(1.0, max(0.0, RIb + mc.dt * (-RIb + sIb) / mc.tau_fast))
        xEb += mc.dt * (-xEb + REb) / mc.tau_r_E
        yEb = min(1.0, max(0.0, yEb + mc.dt * (-yEb + xEb) / tdE))
        xIb += mc.dt * (-xIb + RIb) / mc.tau_r_I
        yIb += mc.dt * (-yIb + xIb) / mc.tau_d_I
        return [REa, RIa, xEa, yEa, xIa, yIa, REb, RIb, xEb, yEb, xIb, yIb]

    st = [0.5] * 12
    for _ in range(int(round(8.0 / mc.dt))):
        st = step_pair(st)
    nrec = int(round(1.5 / mc.dt))
    St = np.empty((12, nrec))
    for n in range(nrec):
        st = step_pair(st)
        St[:, n] = st
    yd = St[3] - St[3].mean()
    up2 = np.where((yd[:-1] < 0.0) & (yd[1:] >= 0.0))[0]
    p0, p1 = int(up2[0]), int(up2[1])
    per = p1 - p0
    idx = p0 + np.round(np.linspace(0, per, nph, endpoint=False)).astype(int)

    Pab = np.empty(nph)
    Pba = np.empty(nph)
    for k, ii in enumerate(idx):
        s0 = list(St[:, ii])
        s_u = list(s0)
        s_a = list(s0)
        s_a[0] = min(1.0, s_a[0] + eps)
        s_b = list(s0)
        s_b[6] = min(1.0, s_b[6] + eps)
        diff_ab = 0.0
        diff_ba = 0.0
        for _ in range(per):
            s_u = step_pair(s_u)
            s_a = step_pair(s_a)
            s_b = step_pair(s_b)
            diff_ab += (s_a[9] - s_u[9]) ** 2
            diff_ba += (s_b[3] - s_u[3]) ** 2
        Pab[k] = np.sqrt(diff_ab / per)
        Pba[k] = np.sqrt(diff_ba / per)

    return dict(amp=amp, period_steps=per, period_ms=per * mc.dt * 1e3, mean_y=thr, Pab=Pab, Pba=Pba)


def run():
    mc.set_style()
    kappa = mc.KAPPA
    kHalf = kappa / 2.0
    burn = 10.0

    td_b = np.linspace(0.018, 0.042, 6)
    T_b = 45.0
    D_b = 0.0008
    nRepB = 30
    modes_2f = ["linearized", "sigmoid", "sigmoid_comp"]
    bti_2f = {m: {"dir": np.empty(td_b.size), "sym": np.empty(td_b.size)} for m in modes_2f}
    for k, td in enumerate(td_b):
        PhB, fhk = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, mc.tau_r_E, td, mc.tau_r_I, mc.tau_d_I, 6.0)
        Pp = PhB + 0.8
        Tk = max(1, int(round(1.0 / (4.0 * max(fhk, 1.0)) / mc.dt_s)))
        y_iso = mc.sim_node(mc.tau_r_E, td, mc.tau_r_I, mc.tau_d_I, Pp, 6.0)
        y_mean = float(y_iso[-int(3.0 / mc.dt):].mean())
        for mode_name, cmode, PA_d, PB_d, P_s in [
            ("linearized", 0, Pp, Pp, Pp),
            ("sigmoid", 1, Pp, Pp, Pp),
            ("sigmoid_comp", 1, Pp, Pp - kappa * y_mean, Pp - kHalf * y_mean),
        ]:
            yAs, yBs = mc.sim_pair_numba(nRepB, mc.tau_r_E, td, mc.tau_r_E, td, mc.tau_r_I, mc.tau_d_I,
                                         P_s, P_s, kHalf, kHalf, T_b, burn, D_b, 0, 0, cmode, 2100 + k)
            yAd, yBd = mc.sim_pair_numba(nRepB, mc.tau_r_E, td, mc.tau_r_E, td, mc.tau_r_I, mc.tau_d_I,
                                         PA_d, PB_d, 0.0, kappa, T_b, burn, D_b, 0, 0, cmode, 2200 + k)
            bti_2f[mode_name]["sym"][k] = np.mean([mc.reversibility_deco(np.vstack([yAs[m], yBs[m]]), Tk, mode="offdiag") for m in range(nRepB)])
            bti_2f[mode_name]["dir"][k] = np.mean([mc.reversibility_deco(np.vstack([yAd[m], yBd[m]]), Tk, mode="offdiag") for m in range(nRepB)])

    N_net = 16
    N_REP = 30
    drive = mc.P_hopf + 0.4
    lag = max(1, int(round(1.0 / (4.0 * max(mc.f_hopf, 1.0)) / mc.dt_s)))
    D_net = 0.0004
    T_net = 25.0
    sym16, dir16 = mc.network_pairs(N_net, N_REP, np.random.default_rng(20261106))
    alpha_vec = np.linspace(0.0, 1.0, 6)
    rec_r = np.empty(len(alpha_vec))
    rec_lin = np.empty(len(alpha_vec))
    rec_sig = np.empty(len(alpha_vec))
    for j, a in enumerate(alpha_vec):
        ws = [(1.0 - a) * x + a * y for x, y in zip(sym16, dir16)]
        rec_r[j] = np.mean([mc.weighted_reciprocity(w) for w in ws])
        Wa = np.stack(ws)
        s_l = mc.sim_networks_numba(Wa, mc.tau_r_E, mc.tau_d_E, mc.tau_r_I, mc.tau_d_I, drive, T_net, burn, D_net, 0, 2300 + j)
        s_s = mc.sim_networks_numba(Wa, mc.tau_r_E, mc.tau_d_E, mc.tau_r_I, mc.tau_d_I, drive, T_net, burn, D_net, 1, 2400 + j)
        rec_lin[j] = np.mean([mc.reversibility_deco(s_l[r], lag, mode="offdiag") for r in range(N_REP)])
        rec_sig[j] = np.mean([mc.reversibility_deco(s_s[r], lag, mode="offdiag") for r in range(N_REP)])

    rho_vec = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    tau_m = np.sqrt(mc.tau_r_E * mc.tau_d_E)
    W_sym16, W_dir16 = np.stack(sym16), np.stack(dir16)
    rho_lin_dir, rho_lin_sym = np.empty(len(rho_vec)), np.empty(len(rho_vec))
    rho_sig_dir, rho_sig_sym = np.empty(len(rho_vec)), np.empty(len(rho_vec))
    for j, rho in enumerate(rho_vec):
        tr_e = tau_m / np.sqrt(rho)
        td_e = tau_m * np.sqrt(rho)
        hopf, freq = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, tr_e, td_e, mc.tau_r_I, mc.tau_d_I, 6.0)
        clag = max(1, int(round(1.0 / (4.0 * max(freq, 1.0)) / mc.dt_s)))
        cdrive = hopf + 0.4
        for arr_d, arr_s, cmode in [(rho_lin_dir, rho_lin_sym, 0), (rho_sig_dir, rho_sig_sym, 1)]:
            ss = mc.sim_networks_numba(W_sym16, tr_e, td_e, mc.tau_r_I, mc.tau_d_I, cdrive, T_net, burn, D_net, cmode, 2500 + j + 10 * cmode)
            sd = mc.sim_networks_numba(W_dir16, tr_e, td_e, mc.tau_r_I, mc.tau_d_I, cdrive, T_net, burn, D_net, cmode, 2600 + j + 10 * cmode)
            arr_s[j] = np.mean([mc.reversibility_deco(ss[r], clag, mode="offdiag") for r in range(N_REP)])
            arr_d[j] = np.mean([mc.reversibility_deco(sd[r], clag, mode="offdiag") for r in range(N_REP)])

    tdE = 0.015
    Ph, _ = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, mc.tau_r_E, tdE, mc.tau_r_I, mc.tau_d_I, 6.0)
    P4 = Ph + 0.8
    nph = 40
    ph4c = np.linspace(0.0, 1.0, nph, endpoint=False)
    det_lin_dir = deterministic_pair_cycle_and_rms(tdE, P4, 0.0, kappa, 0, nph=nph)
    det_lin_sym = deterministic_pair_cycle_and_rms(tdE, P4, kHalf, kHalf, 0, nph=nph)
    det_sig_dir = deterministic_pair_cycle_and_rms(tdE, P4, 0.0, kappa, 1, nph=nph)
    det_sig_sym = deterministic_pair_cycle_and_rms(tdE, P4, kHalf, kHalf, 1, nph=nph)

    phis = np.linspace(0.0, 1.0, 8, endpoint=False)
    targets = np.array([np.nan, -1.0] + list(phis))
    nRep4 = 30
    T4 = 80.0
    D4 = 0.0008
    eps_train = 0.12
    deco_lag = max(1, int(round(0.05 / mc.dt_s)))
    band = (2.0, 8.0)
    nseg = int(round(4.0 * mc.fs_s))
    ov = nseg // 2

    def run_4de(kAB, kBA, info, cmode, seed):
        w01 = np.full(targets.size, kAB)
        w10 = np.full(targets.size, kBA)
        outA, outB = mc.sim_pair_perturbed_numba(
            nRep4, w01, w10, targets, mc.tau_r_E, tdE, mc.tau_r_I, mc.tau_d_I,
            P4, D4, T4, burn, info["mean_y"], info["period_steps"], eps_train, cmode, seed,
        )
        bti = np.empty(targets.size)
        ico = np.empty(targets.size)
        for c in range(targets.size):
            bti[c] = np.mean([mc.reversibility_deco(np.vstack([outA[m, c], outB[m, c]]), deco_lag, mode="offdiag") for m in range(nRep4)])
            fw, _, _, abs_ic = mc.pooled_spectra(outA[:, c], outB[:, c], mc.fs_s, nseg, ov)
            fm = (fw >= band[0]) & (fw <= band[1])
            ico[c] = float(abs_ic[fm].mean())
        return dict(bti=bti, ico=ico)

    p4_lin_dir = run_4de(0.0, kappa, det_lin_dir, 0, 2700)
    p4_lin_sym = run_4de(kHalf, kHalf, det_lin_sym, 0, 2750)
    p4_sig_dir = run_4de(0.0, kappa, det_sig_dir, 1, 2800)
    p4_sig_sym = run_4de(kHalf, kHalf, det_sig_sym, 1, 2850)

    fig = mc.figure(width="double", height=4.5)
    gs = fig.add_gridspec(2, 3, hspace=0.44, wspace=0.45)

    ax = fig.add_subplot(gs[0, 0])
    td_ms = td_b * 1e3
    ax.plot(td_ms, bti_2f["linearized"]["dir"], "o-", color=mc.C_DIR, ms=3, label="Lin Dir")
    ax.plot(td_ms, bti_2f["sigmoid"]["dir"], "^--", color=mc.NPG_COLORS["salmon"], ms=3, label="Sig Dir")
    ax.plot(td_ms, bti_2f["sigmoid_comp"]["dir"], "d:", color=mc.C_GREEN, ms=3, label="Sig-comp Dir")
    ax.plot(td_ms, bti_2f["linearized"]["sym"], "s-", color=mc.C_SYM, ms=3, label="Lin Sym")
    ax.plot(td_ms, bti_2f["sigmoid"]["sym"], "v--", color=mc.NPG_COLORS["lavender"], ms=3, label="Sig Sym")
    ax.set_xlabel("$\\tau_d$ (ms)")
    ax.set_ylabel("Bivariate irreversibility")
    ax.legend(fontsize=4.6, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "a")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(rec_r, rec_lin, "o-", color=mc.C_SYM, ms=3, label="Linearised")
    ax.plot(rec_r, rec_sig, "s--", color=mc.C_DIR, ms=3, label="Sigmoid")
    ax.set_xlabel("Network reciprocity $r$")
    ax.set_ylabel("Global irreversibility ($N=16$)")
    ax.legend(fontsize=5.5, loc="upper right")
    mc.despine(ax)
    mc.panel_label(ax, "b")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(rho_vec, rho_lin_dir, "o-", color=mc.C_DIR, ms=3, label="Lin Dir")
    ax.plot(rho_vec, rho_sig_dir, "^--", color=mc.NPG_COLORS["salmon"], ms=3, label="Sig Dir")
    ax.plot(rho_vec, rho_lin_sym, "s-", color=mc.C_SYM, ms=3, label="Lin Sym")
    ax.plot(rho_vec, rho_sig_sym, "v--", color=mc.NPG_COLORS["lavender"], ms=3, label="Sig Sym")
    ax.set_xlabel("Synaptic asymmetry $\\rho$")
    ax.set_ylabel("Global irreversibility ($N=16$)")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "c")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ph4c, det_lin_dir["Pab"], "-", color=mc.C_DIR, label="Lin Dir A$\\to$B")
    ax.plot(ph4c, det_sig_dir["Pab"], "--", color=mc.NPG_COLORS["salmon"], label="Sig Dir A$\\to$B")
    ax.plot(ph4c, det_lin_sym["Pab"], "-", color=mc.C_SYM, label="Lin Sym")
    ax.plot(ph4c, det_sig_sym["Pab"], "--", color=mc.NPG_COLORS["lavender"], label="Sig Sym")
    ax.set_xlabel("Perturbation phase")
    ax.set_ylabel("Propagated response (rms)")
    ax.legend(fontsize=4.8, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "d")

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(phis, p4_lin_dir["bti"][2:], "o-", color=mc.C_DIR, ms=3, label="Lin Dir")
    ax.plot(phis, p4_sig_dir["bti"][2:], "^--", color=mc.NPG_COLORS["salmon"], ms=3, label="Sig Dir")
    ax.plot(phis, p4_lin_sym["bti"][2:], "s-", color=mc.C_SYM, ms=3, label="Lin Sym")
    ax.plot(phis, p4_sig_sym["bti"][2:], "v--", color=mc.NPG_COLORS["lavender"], ms=3, label="Sig Sym")
    ax.set_xlabel("Phase of perturbation $\\phi$")
    ax.set_ylabel("Bivariate irreversibility")
    ax.legend(fontsize=5.0, loc="upper left")
    mc.despine(ax)
    mc.panel_label(ax, "e")

    ax = fig.add_subplot(gs[1, 2])
    ax.plot(phis, p4_lin_dir["ico"][2:], "o-", color=mc.C_DIR, ms=3, label="Lin Dir")
    ax.plot(phis, p4_sig_dir["ico"][2:], "^--", color=mc.NPG_COLORS["salmon"], ms=3, label="Sig Dir")
    ax.plot(phis, p4_lin_sym["ico"][2:], "s-", color=mc.C_SYM, ms=3, label="Lin Sym")
    ax.plot(phis, p4_sig_sym["ico"][2:], "v--", color=mc.NPG_COLORS["lavender"], ms=3, label="Sig Sym")
    ax.axhline(p4_sig_sym["ico"][0], ls=":", color=mc.C_SYM, lw=0.7)
    ax.set_xlabel("Phase of perturbation $\\phi$")
    ax.set_ylabel("$|$Imaginary coherency$|$")
    ax.legend(fontsize=5.0, loc="center left")
    mc.despine(ax)
    mc.panel_label(ax, "f")

    mc.save_figure(fig, os.path.join(FIG_OUT, "figS4"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    run()
