"""Heterogeneous local synaptic kinetics control under symmetric structural coupling."""

import os
import sys
import numpy as np

LIB_DIR = os.path.dirname(os.path.abspath(__file__))
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import model_core as mc  # noqa: E402


def run_heterogeneous_kinetics():
    """Exact symmetric structural coupling (kAB=kBA=0.25) with tau_d,A != tau_d,B."""
    print("[Supp Fig S2] Heterogeneous local kinetics under symmetric structural coupling...", flush=True)
    kappa = mc.KAPPA
    kHalf = kappa / 2.0
    tdA = 0.015
    tdB_list = np.array([0.015, 0.020, 0.025, 0.030, 0.035, 0.040])

    PhA, fhA = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, mc.tau_r_E, tdA, mc.tau_r_I, mc.tau_d_I, 6.0)
    P_sub_A = PhA - 0.30
    _, _, gEA, gIA = mc.fp_newton(P_sub_A)
    pA_sub = dict(trE=mc.tau_r_E, tdE=tdA, trI=mc.tau_r_I, tdI=mc.tau_d_I, tf=mc.tau_fast, gE=gEA, gI=gIA)

    f_vec = np.linspace(1.0, 15.0, 200)
    w_vec = 2.0 * np.pi * f_vec
    band_sub = (2.0, 8.0)
    bm = (f_vec >= band_sub[0]) & (f_vec <= band_sub[1])

    lr_bench = mc.twonode_linear_response(w_vec, pA_sub, pA_sub, 0.0, kappa)
    bench_sub_imcoh = float(np.abs(lr_bench["icoh_y"][bm]).mean())
    bench_sub_pdc_asym = float((lr_bench["pdc_schur_AB"][bm] - lr_bench["pdc_schur_BA"][bm]).mean())

    M_ens = 30
    T_sim = 60.0
    burn = 10.0
    D = 0.0008
    nseg = int(round(4.0 * mc.fs_s))
    ov = nseg // 2

    P_sup_A = PhA + 0.80
    yAd_b, yBd_b = mc.sim_pair_numba(
        M_ens, mc.tau_r_E, tdA, mc.tau_r_E, tdA, mc.tau_r_I, mc.tau_d_I,
        P_sup_A, P_sup_A, 0.0, kappa, T_sim, burn, D, 0, 0, 0, 4100,
    )
    fw, _, _, abs_ic_b = mc.pooled_spectra(yAd_b, yBd_b, mc.fs_s, nseg, ov)
    fm_s = (fw >= 2.0) & (fw <= 8.0)
    bench_sup_imcoh = float(abs_ic_b[fm_s].mean())
    lag_b = max(1, int(round(1.0 / (4.0 * fhA) / mc.dt_s)))
    bench_sup_bti = float(np.mean([
        mc.reversibility_deco(np.vstack([yAd_b[m], yBd_b[m]]), lag_b, mode="offdiag")
        for m in range(M_ens)
    ]))

    def mvar_pdc_asym(yA, yB, band_rng):
        dt_m = mc.dt_s * 10
        fb = np.linspace(band_rng[0], band_rng[1], 30)
        vals = []
        for m in range(yA.shape[0]):
            X = np.vstack([yA[m, ::10], yB[m, ::10]])
            X = X - X.mean(axis=1, keepdims=True)
            Aks, Sig = mc.fit_var(X, 15)
            p_ab = mc.var_pdc(Aks, Sig, fb, dt_m, 0, 1).mean()
            p_ba = mc.var_pdc(Aks, Sig, fb, dt_m, 1, 0).mean()
            vals.append(p_ab - p_ba)
        return float(np.mean(vals))

    bench_sup_mvar_asym = mvar_pdc_asym(yAd_b, yBd_b, (2.0, 8.0))

    sub_coh = np.empty(tdB_list.size)
    sub_imcoh_an = np.empty(tdB_list.size)
    sub_imcoh_sim = np.empty(tdB_list.size)
    sub_pdc_asym = np.empty(tdB_list.size)
    sub_mvar_asym = np.empty(tdB_list.size)

    sup_coh = np.empty(tdB_list.size)
    sup_imcoh = np.empty(tdB_list.size)
    sup_mvar_asym = np.empty(tdB_list.size)
    sup_bti = np.empty(tdB_list.size)

    for k, tdB in enumerate(tdB_list):
        PhB, fhB = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, mc.tau_r_E, tdB, mc.tau_r_I, mc.tau_d_I, 6.0)
        P_sub_B = PhB - 0.30
        P_sup_B = PhB + 0.80
        _, _, gEB, gIB = mc.fp_newton(P_sub_B)
        pB_sub = dict(trE=mc.tau_r_E, tdE=tdB, trI=mc.tau_r_I, tdI=mc.tau_d_I, tf=mc.tau_fast, gE=gEB, gI=gIB)

        lr = mc.twonode_linear_response(w_vec, pA_sub, pB_sub, kHalf, kHalf)
        sub_coh[k] = float(lr["coh_y"][bm].mean())
        sub_imcoh_an[k] = float(np.abs(lr["icoh_y"][bm]).mean())
        sub_pdc_asym[k] = float((lr["pdc_schur_AB"][bm] - lr["pdc_schur_BA"][bm]).mean())

        yAs, yBs = mc.sim_pair_numba(
            M_ens, mc.tau_r_E, tdA, mc.tau_r_E, tdB, mc.tau_r_I, mc.tau_d_I,
            P_sub_A, P_sub_B, kHalf, kHalf, T_sim, burn, D, 0, 0, 0, 4200 + k,
        )
        fw, _, _, abs_ic_sub = mc.pooled_spectra(yAs, yBs, mc.fs_s, nseg, ov)
        fm_sub = (fw >= 2.0) & (fw <= 8.0)
        sub_imcoh_sim[k] = float(abs_ic_sub[fm_sub].mean())
        sub_mvar_asym[k] = mvar_pdc_asym(yAs, yBs, (2.0, 8.0))

        yAs_p, yBs_p = mc.sim_pair_numba(
            M_ens, mc.tau_r_E, tdA, mc.tau_r_E, tdB, mc.tau_r_I, mc.tau_d_I,
            P_sup_A, P_sup_B, kHalf, kHalf, T_sim, burn, D, 0, 0, 0, 4300 + k,
        )
        fw, coh_sp, _, abs_ic_sp = mc.pooled_spectra(yAs_p, yBs_p, mc.fs_s, nseg, ov)
        fm_sp = (fw >= 2.0) & (fw <= 8.0)
        sup_coh[k] = float(coh_sp[fm_sp].mean())
        sup_imcoh[k] = float(abs_ic_sp[fm_sp].mean())
        sup_mvar_asym[k] = mvar_pdc_asym(yAs_p, yBs_p, (2.0, 8.0))
        lag_m = max(1, int(round(1.0 / (4.0 * 0.5 * (fhA + fhB)) / mc.dt_s)))
        sup_bti[k] = float(np.mean([
            mc.reversibility_deco(np.vstack([yAs_p[m], yBs_p[m]]), lag_m, mode="offdiag")
            for m in range(M_ens)
        ]))

    return dict(
        tdB_ms=tdB_list * 1e3,
        sub_coh=sub_coh, sub_imcoh_an=sub_imcoh_an, sub_imcoh_sim=sub_imcoh_sim,
        sub_pdc_asym=sub_pdc_asym, sub_mvar_asym=sub_mvar_asym,
        sup_coh=sup_coh, sup_imcoh=sup_imcoh, sup_mvar_asym=sup_mvar_asym, sup_bti=sup_bti,
        bench_sub_imcoh=bench_sub_imcoh, bench_sub_pdc_asym=bench_sub_pdc_asym,
        bench_sup_imcoh=bench_sup_imcoh, bench_sup_bti=bench_sup_bti,
        bench_sup_mvar_asym=bench_sup_mvar_asym,
    )
