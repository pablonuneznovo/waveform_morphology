"""Shared model, analytical, Numba simulation, and estimation utilities for the validation suite."""

import os
from math import exp
import numpy as np
from numba import njit, prange
from scipy.optimize import root
from scipy.signal import welch, csd, find_peaks
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Style & figure helpers (matching paper_figure_code_simple NPG aesthetics)
# ---------------------------------------------------------------------------
NPG_COLORS = {
    'red': '#E64B35',
    'teal': '#4DBBD5',
    'green': '#00A087',
    'navy': '#3C5488',
    'salmon': '#F39B7F',
    'lavender': '#8491B4',
    'yellow': '#FED439',
    'purple': '#7E6148',
    'gray': '#8C8C8C',
    'lightgray': '#E5E5E5',
}

NPG_PALETTE = [
    NPG_COLORS['red'],
    NPG_COLORS['teal'],
    NPG_COLORS['green'],
    NPG_COLORS['navy'],
    NPG_COLORS['salmon'],
    NPG_COLORS['lavender'],
    NPG_COLORS['yellow'],
    NPG_COLORS['purple'],
]

C_DIR = NPG_COLORS['red']
C_SYM = NPG_COLORS['navy']
C_MORPH = NPG_COLORS['teal']
C_GREEN = NPG_COLORS['green']
C_BASE = NPG_COLORS['gray']

NN_RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 7,
    'axes.linewidth': 0.5,
    'axes.labelsize': 8,
    'axes.labelpad': 3,
    'axes.titlesize': 8,
    'axes.titlepad': 4,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.prop_cycle': mpl.cycler(color=NPG_PALETTE),
    'xtick.major.size': 3,
    'xtick.minor.size': 1.5,
    'xtick.major.width': 0.5,
    'xtick.minor.width': 0.5,
    'xtick.direction': 'in',
    'xtick.labelsize': 7,
    'xtick.major.pad': 2,
    'ytick.major.size': 3,
    'ytick.minor.size': 1.5,
    'ytick.major.width': 0.5,
    'ytick.minor.width': 0.5,
    'ytick.direction': 'in',
    'ytick.labelsize': 7,
    'ytick.major.pad': 2,
    'lines.linewidth': 1.0,
    'lines.markersize': 4,
    'legend.fontsize': 6.5,
    'legend.frameon': False,
    'legend.handlelength': 1.2,
    'legend.handletextpad': 0.4,
    'legend.labelspacing': 0.3,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'image.cmap': 'RdBu_r',
}


def set_style():
    mpl.rcParams.update(NN_RC)


FIG_WIDTH = {'single': 3.346, 'onehalf': 4.488, 'double': 6.929}


def figure(width='double', height=None, panels_rows=1):
    w = FIG_WIDTH.get(width, FIG_WIDTH['double'])
    h = height if height is not None else 2.0 * panels_rows
    return plt.figure(figsize=(w, h))


def despine(ax, which=('top', 'right')):
    for spine in which:
        ax.spines[spine].set_visible(False)


def panel_label(ax, label, x=-0.16, y=1.08):
    ax.text(x, y, str(label), transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='top', ha='right')


def n_shade_ramp(base_hex, n):
    cmap = LinearSegmentedColormap.from_list('n_ramp', ['#FFFFFF', base_hex], N=256)
    return cmap(np.linspace(0.35, 0.95, n))


def save_figure(fig, path_stem, formats=('png', 'svg'), dpi=300):
    dname = os.path.dirname(path_stem)
    if dname:
        os.makedirs(dname, exist_ok=True)
    for fmt in formats:
        out = f'{path_stem}.{fmt}'
        fig.savefig(out, format=fmt, dpi=dpi, bbox_inches='tight', pad_inches=0.02)
        print(f'Saved: {out}', flush=True)


# ---------------------------------------------------------------------------
# Baseline model parameters (matching Table S1)
# ---------------------------------------------------------------------------
tau_fast = 0.005
tau_r_E, tau_d_E = (0.003, 0.035)
tau_r_I, tau_d_I = (0.005, 0.025)
c_EE, c_IE, c_EI, c_II = (16.0, 12.0, 15.0, 3.0)
sigma_sig = 1.0
theta_E, theta_I = (4.5, 4.0)
dt = 0.0001
ds = 10
dt_s = dt * ds
fs = 1.0 / dt
fs_s = 1.0 / dt_s
KAPPA = 0.5


def Gam(w, tr, td):
    return 1.0 / ((1.0 + 1j * w * tr) * (1.0 + 1j * w * td))


def fp_newton(P, thE=theta_E, thI=theta_I, sg=sigma_sig, n_iter=80):
    """Fixed point (RE*, RI*) and local gains (gE, gI) for isolated node."""
    RE, RI = (0.5, 0.5)
    for _ in range(n_iter):
        uE = c_EE * RE - c_IE * RI - thE + P
        uI = c_EI * RE - c_II * RI - thI
        SE = 1.0 / (1.0 + exp(-uE / sg))
        SI = 1.0 / (1.0 + exp(-uI / sg))
        g1 = RE - SE
        g2 = RI - SI
        dSE = SE * (1.0 - SE) / sg
        dSI = SI * (1.0 - SI) / sg
        J11 = 1.0 - dSE * c_EE
        J12 = dSE * c_IE
        J21 = -dSI * c_EI
        J22 = 1.0 + dSI * c_II
        det = J11 * J22 - J12 * J21
        if abs(det) < 1e-12:
            break
        RE -= (J22 * g1 - J12 * g2) / det
        RI -= (-J21 * g1 + J11 * g2) / det
        RE = min(1.0 - 1e-12, max(1e-12, RE))
        RI = min(1.0 - 1e-12, max(1e-12, RI))
    uE = c_EE * RE - c_IE * RI - thE + P
    uI = c_EI * RE - c_II * RI - thI
    SE = 1.0 / (1.0 + exp(-uE / sg))
    SI = 1.0 / (1.0 + exp(-uI / sg))
    return (RE, RI, SE * (1.0 - SE) / sg, SI * (1.0 - SI) / sg)


def _max_complex_eig(P, sg, thE, thI, trE, tdE, trI, tdI, tf):
    _, _, gE, gI = fp_newton(P, thE, thI, sg)
    J = np.zeros((6, 6))
    J[0, 0] = -1.0 / tf
    J[0, 3] = gE * c_EE / tf
    J[0, 5] = -gE * c_IE / tf
    J[1, 1] = -1.0 / tf
    J[1, 3] = gI * c_EI / tf
    J[1, 5] = -gI * c_II / tf
    J[2, 0] = 1.0 / trE
    J[2, 2] = -1.0 / trE
    J[3, 2] = 1.0 / tdE
    J[3, 3] = -1.0 / tdE
    J[4, 1] = 1.0 / trI
    J[4, 4] = -1.0 / trI
    J[5, 4] = 1.0 / tdI
    J[5, 5] = -1.0 / tdI
    ev = np.linalg.eigvals(J)
    cx = ev[(np.abs(ev.imag) > 1e-6) & (ev.imag > 0)]
    if cx.size == 0:
        return (np.nan, np.nan)
    idx = np.argmax(cx.real)
    return (float(cx[idx].real), float(cx[idx].imag / (2.0 * np.pi)))


def scan_bif(sg, thE, thI, trE, tdE, trI, tdI, P_max, tf=tau_fast, refine=True):
    """Locate supercritical Hopf bifurcation (P_Hopf, f_Hopf) with optional bisection."""
    Ps = np.linspace(0.0, P_max, 250)
    mRc = np.full(Ps.size, np.nan)
    fc = np.full(Ps.size, np.nan)
    for k, Pk in enumerate(Ps):
        mRc[k], fc[k] = _max_complex_eig(Pk, sg, thE, thI, trE, tdE, trI, tdI, tf)
    cross = np.where((mRc[:-1] < 0) & (mRc[1:] > 0))[0]
    if cross.size == 0:
        return (np.nan, np.nan)
    i0 = int(cross[0])
    if not refine:
        return (float(Ps[i0]), float(fc[i0]))
    lo, hi = float(Ps[i0]), float(Ps[i0 + 1])
    f_mid = float(fc[i0])
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        rm, fm = _max_complex_eig(mid, sg, thE, thI, trE, tdE, trI, tdI, tf)
        if np.isnan(rm):
            break
        f_mid = fm
        if rm < 0:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi), f_mid)


P_hopf, f_hopf = scan_bif(sigma_sig, theta_E, theta_I, tau_r_E, tau_d_E, tau_r_I, tau_d_I, 6.0)


# ---------------------------------------------------------------------------
# Exact two-node linear response (heterogeneous nodes + delays + Schur gPDC)
# ---------------------------------------------------------------------------
def twonode_linear_response(
    w,
    params_A,
    params_B,
    kAB,
    kBA,
    delay_AB=0.0,
    delay_BA=0.0,
    D_EA=1.0,
    D_IA=1.0,
    D_EB=1.0,
    D_IB=1.0,
):
    """Compute exact 4x4 linear-response spectra and Schur-complement gPDC.

    Convention matches figure_2.py:
        kBA is the coupling from A to B (A -> B).
        kAB is the coupling from B to A (B -> A).
        delay_BA is delay from A to B; delay_AB is delay from B to A.
    params_X is a dict with keys: trE, tdE, trI, tdI, tf, gE, gI.
    """
    n = w.size
    coh_y = np.empty(n)
    icoh_y = np.empty(n)
    coh_R = np.empty(n)
    icoh_R = np.empty(n)
    pdc_schur_AB = np.empty(n)
    pdc_schur_BA = np.empty(n)
    pdc_legacy_AB = np.empty(n)
    pdc_legacy_BA = np.empty(n)

    Q = np.diag([D_EA, D_IA, D_EB, D_IB]).astype(complex)

    for k in range(n):
        wk = w[k]
        HE_A = Gam(wk, params_A['trE'], params_A['tdE'])
        HI_A = Gam(wk, params_A['trI'], params_A['tdI'])
        HE_B = Gam(wk, params_B['trE'], params_B['tdE'])
        HI_B = Gam(wk, params_B['trI'], params_B['tdI'])

        aA = 1.0 + 1j * wk * params_A['tf'] - params_A['gE'] * c_EE * HE_A
        bA = params_A['gE'] * c_IE * HI_A
        cA = -params_A['gI'] * c_EI * HE_A
        dA = 1.0 + 1j * wk * params_A['tf'] + params_A['gI'] * c_II * HI_A

        aB = 1.0 + 1j * wk * params_B['tf'] - params_B['gE'] * c_EE * HE_B
        bB = params_B['gE'] * c_IE * HI_B
        cB = -params_B['gI'] * c_EI * HE_B
        dB = 1.0 + 1j * wk * params_B['tf'] + params_B['gI'] * c_II * HI_B

        K_AB = -params_A['gE'] * kAB * HE_B * np.exp(-1j * wk * delay_AB)
        K_BA = -params_B['gE'] * kBA * HE_A * np.exp(-1j * wk * delay_BA)

        M = np.array(
            [
                [aA, bA, K_AB, 0.0],
                [cA, dA, 0.0, 0.0],
                [K_BA, 0.0, aB, bB],
                [0.0, 0.0, cB, dB],
            ],
            dtype=complex,
        )
        G = np.linalg.inv(M)
        SR = G @ Q @ G.conj().T

        # Firing-rate coherence & imaginary coherency (matching Im(S_AB) = Im(<R_A R_B*>))
        den_R = np.sqrt(SR[0, 0].real * SR[2, 2].real)
        coh_R[k] = abs(SR[0, 2]) / den_R
        icoh_R[k] = SR[0, 2].imag / den_R

        # Filtered synaptic output spectra: S_y[0,2] = HE_A * conj(HE_B) * S_R[0,2]
        Syy_AA = (abs(HE_A) ** 2) * SR[0, 0].real
        Syy_BB = (abs(HE_B) ** 2) * SR[2, 2].real
        Syy_AB = HE_A * np.conj(HE_B) * SR[0, 2]
        den_y = np.sqrt(Syy_AA * Syy_BB)
        coh_y[k] = abs(Syy_AB) / den_y
        icoh_y[k] = Syy_AB.imag / den_y

        # Exact Schur-complement gPDC retaining inhibitory feedback loop
        aA_eff = aA - (bA * cA) / dA
        aB_eff = aB - (bB * cB) / dB
        sigA2_eff = D_EA + (abs(bA / dA) ** 2) * D_IA
        sigB2_eff = D_EB + (abs(bB / dB) ** 2) * D_IB

        term_AA = (abs(aA_eff) ** 2) / sigA2_eff
        term_BB = (abs(aB_eff) ** 2) / sigB2_eff
        term_BA = (abs(K_BA) ** 2) / sigB2_eff  # A -> B
        term_AB = (abs(K_AB) ** 2) / sigA2_eff  # B -> A

        pdc_schur_AB[k] = term_BA / (term_AA + term_BA)
        pdc_schur_BA[k] = term_AB / (term_BB + term_AB)

        # Legacy excitatory-only gPDC from figure_2.py
        pdc_legacy_AB[k] = (abs(K_BA) ** 2 / D_EB) / (abs(aA) ** 2 / D_EA + abs(K_BA) ** 2 / D_EB)
        pdc_legacy_BA[k] = (abs(K_AB) ** 2 / D_EA) / (abs(aB) ** 2 / D_EB + abs(K_AB) ** 2 / D_EA)

    return dict(
        coh_y=coh_y,
        icoh_y=icoh_y,
        coh_R=coh_R,
        icoh_R=icoh_R,
        pdc_schur_AB=pdc_schur_AB,
        pdc_schur_BA=pdc_schur_BA,
        pdc_legacy_AB=pdc_legacy_AB,
        pdc_legacy_BA=pdc_legacy_BA,
    )


# ---------------------------------------------------------------------------
# Deterministic single-node & two-node integrators
# ---------------------------------------------------------------------------
def sim_node(trE, tdE, trI, tdI, P, T, tf=tau_fast, y0=0.5):
    N = int(round(T / dt))
    RE = RI = xE = yE = xI = yI = float(y0)
    out = np.empty(N)
    for n in range(N):
        uE = c_EE * yE - c_IE * yI - theta_E + P
        uI = c_EI * yE - c_II * yI - theta_I
        SE = 1.0 / (1.0 + exp(-uE / sigma_sig))
        SI = 1.0 / (1.0 + exp(-uI / sigma_sig))
        RE = min(1.0, max(0.0, RE + dt * (-RE + SE) / tf))
        RI = min(1.0, max(0.0, RI + dt * (-RI + SI) / tf))
        xE += dt * (-xE + RE) / trE
        yE += dt * (-yE + xE) / tdE
        xI += dt * (-xI + RI) / trI
        yI += dt * (-yI + xI) / tdI
        yE = min(1.0, max(0.0, yE))
        out[n] = yE
    return out


# ---------------------------------------------------------------------------
# Numba-accelerated stochastic integrators (linearized/sigmoid, delays, burn-in)
# ---------------------------------------------------------------------------
@njit(parallel=True)
def sim_pair_numba(
    M,
    trE_A,
    tdE_A,
    trE_B,
    tdE_B,
    trI,
    tdI,
    P_A,
    P_B,
    kAB,
    kBA,
    T_sim,
    burn_in,
    D,
    delay_AB_steps,
    delay_BA_steps,
    coupling_mode,
    seed,
    tf=0.005,
    ds_out=10,
):
    """Simulate M realizations of two coupled nodes in parallel.

    coupling_mode: 0 = linearized (kappa * S'(uE) * y_other), 1 = sigmoid (S(uE + kappa * y_other)).
    kBA: A -> B; kAB: B -> A.
    """
    n_burn = int(round(burn_in / dt))
    n_rec = int(round(T_sim / dt))
    n_tot = n_burn + n_rec
    n_out = n_rec // ds_out
    yA_out = np.empty((M, n_out))
    yB_out = np.empty((M, n_out))
    sq = np.sqrt(2.0 * D / dt)
    buf_len = max(1, max(delay_AB_steps, delay_BA_steps) + 1)

    for m in prange(M):
        np.random.seed(seed + m)
        REa = RIa = xEa = yEa = xIa = yIa = 0.5
        REb = RIb = xEb = yEb = xIb = yIb = 0.5
        bufA = np.full(buf_len, 0.5)
        bufB = np.full(buf_len, 0.5)
        head = 0
        out_idx = 0

        for step in range(n_tot):
            idx_del_B = (head - delay_AB_steps) % buf_len
            idx_del_A = (head - delay_BA_steps) % buf_len
            yEb_del = bufB[idx_del_B]
            yEa_del = bufA[idx_del_A]

            if coupling_mode == 1:
                uEa = c_EE * yEa - c_IE * yIa - theta_E + P_A + kAB * yEb_del
                uEb = c_EE * yEb - c_IE * yIb - theta_E + P_B + kBA * yEa_del
                cA = 0.0
                cB = 0.0
            else:
                uEa = c_EE * yEa - c_IE * yIa - theta_E + P_A
                uEb = c_EE * yEb - c_IE * yIb - theta_E + P_B
                sEa_tmp = 1.0 / (1.0 + exp(-uEa / sigma_sig))
                sEb_tmp = 1.0 / (1.0 + exp(-uEb / sigma_sig))
                cA = kAB * (sEa_tmp * (1.0 - sEa_tmp) / sigma_sig) * yEb_del / tf
                cB = kBA * (sEb_tmp * (1.0 - sEb_tmp) / sigma_sig) * yEa_del / tf

            uIa = c_EI * yEa - c_II * yIa - theta_I
            uIb = c_EI * yEb - c_II * yIb - theta_I

            sEa = 1.0 / (1.0 + exp(-uEa / sigma_sig))
            sIa = 1.0 / (1.0 + exp(-uIa / sigma_sig))
            sEb = 1.0 / (1.0 + exp(-uEb / sigma_sig))
            sIb = 1.0 / (1.0 + exp(-uIb / sigma_sig))

            REa = min(1.0, max(0.0, REa + dt * ((-REa + sEa) / tf + cA + sq * np.random.standard_normal())))
            RIa = min(1.0, max(0.0, RIa + dt * ((-RIa + sIa) / tf + sq * np.random.standard_normal())))
            xEa += dt * (-xEa + REa) / trE_A
            yEa = min(1.0, max(0.0, yEa + dt * (-yEa + xEa) / tdE_A))
            xIa += dt * (-xIa + RIa) / trI
            yIa += dt * (-yIa + xIa) / tdI

            REb = min(1.0, max(0.0, REb + dt * ((-REb + sEb) / tf + cB + sq * np.random.standard_normal())))
            RIb = min(1.0, max(0.0, RIb + dt * ((-RIb + sIb) / tf + sq * np.random.standard_normal())))
            xEb += dt * (-xEb + REb) / trE_B
            yEb = min(1.0, max(0.0, yEb + dt * (-yEb + xEb) / tdE_B))
            xIb += dt * (-xIb + RIb) / trI
            yIb += dt * (-yIb + xIb) / tdI

            head = (head + 1) % buf_len
            bufA[head] = yEa
            bufB[head] = yEb

            if step >= n_burn:
                rec_step = step - n_burn
                if (rec_step + 1) % ds_out == 0 and out_idx < n_out:
                    yA_out[m, out_idx] = yEa
                    yB_out[m, out_idx] = yEb
                    out_idx += 1

    return yA_out, yB_out


@njit(parallel=True)
def sim_networks_numba(
    weights,
    tr_e,
    td_e,
    tr_i,
    td_i,
    drive,
    duration,
    burn_in,
    noise,
    coupling_mode,
    seed,
    tf=0.005,
    ds_out=10,
):
    """Simulate N_rep networks with burn-in and linearized (0) or sigmoid (1) coupling."""
    n_rep, n_nodes, _ = weights.shape
    n_burn = int(round(burn_in / dt))
    n_rec = int(round(duration / dt))
    n_tot = n_burn + n_rec
    n_samples = n_rec // ds_out
    output = np.empty((n_rep, n_nodes, n_samples))
    noise_scale = np.sqrt(2.0 * noise / dt)

    for rep in prange(n_rep):
        np.random.seed(seed + rep)
        re = np.full(n_nodes, 0.5)
        ri = np.full(n_nodes, 0.5)
        xe = re.copy()
        ye = re.copy()
        xi = ri.copy()
        yi = ri.copy()
        ue = np.empty(n_nodes)
        ui = np.empty(n_nodes)
        coupling = np.empty(n_nodes)
        sample = 0

        for step in range(n_tot):
            for node in range(n_nodes):
                weighted = 0.0
                for source in range(n_nodes):
                    weighted += weights[rep, node, source] * ye[source]
                if coupling_mode == 1:
                    ue[node] = c_EE * ye[node] - c_IE * yi[node] - theta_E + drive + weighted
                    coupling[node] = 0.0
                else:
                    ue_val = c_EE * ye[node] - c_IE * yi[node] - theta_E + drive
                    ue[node] = ue_val
                    se_tmp = 1.0 / (1.0 + exp(-ue_val / sigma_sig))
                    coupling[node] = se_tmp * (1.0 - se_tmp) / sigma_sig * weighted / tf
                ui[node] = c_EI * ye[node] - c_II * yi[node] - theta_I

            for node in range(n_nodes):
                se = 1.0 / (1.0 + exp(-ue[node] / sigma_sig))
                si = 1.0 / (1.0 + exp(-ui[node] / sigma_sig))
                re_new = re[node] + dt * ((-re[node] + se) / tf + coupling[node] + noise_scale * np.random.standard_normal())
                ri_new = ri[node] + dt * ((-ri[node] + si) / tf + noise_scale * np.random.standard_normal())
                re[node] = min(1.0, max(0.0, re_new))
                ri[node] = min(1.0, max(0.0, ri_new))
                xe[node] += dt * (-xe[node] + re[node]) / tr_e
                ye[node] = min(1.0, max(0.0, ye[node] + dt * (-ye[node] + xe[node]) / td_e))
                xi[node] += dt * (-xi[node] + ri[node]) / tr_i
                yi[node] += dt * (-yi[node] + xi[node]) / td_i

            if step >= n_burn:
                rec_step = step - n_burn
                if (rec_step + 1) % ds_out == 0 and sample < n_samples:
                    for node in range(n_nodes):
                        output[rep, node, sample] = ye[node]
                    sample += 1

    return output


@njit(parallel=True)
def sim_pair_perturbed_numba(
    M,
    w01,
    w10,
    targets,
    tr_e,
    td_e,
    tr_i,
    td_i,
    P,
    D,
    T_sim,
    burn_in,
    thr,
    period_steps,
    eps,
    coupling_mode,
    seed,
    tf=0.005,
    ds_out=10,
):
    """Simulate M realizations of phase-locked perturbation trains across C conditions.

    targets[c]: NaN = unperturbed, <0 = random phase per cycle, >=0 = target phase fraction.
    Perturbations begin after burn_in so identical initial conditions settle first.
    """
    C = targets.shape[0]
    n_burn = int(round(burn_in / dt))
    n_rec = int(round(T_sim / dt))
    n_tot = n_burn + n_rec
    n_out = n_rec // ds_out
    outA = np.empty((M, C, n_out))
    outB = np.empty((M, C, n_out))
    sq = np.sqrt(2.0 * D / dt)

    for m in prange(M):
        np.random.seed(seed + m)
        for c in range(C):
            REa = RIa = xEa = yEa = xIa = yIa = 0.5
            REb = RIb = xEb = yEb = xIb = yIb = 0.5
            prev = 0.5
            last_cross = -10 * period_steps
            fired = True
            ph = 0.0 if (np.isnan(targets[c]) or targets[c] < 0.0) else targets[c]
            out_idx = 0

            for step in range(n_tot):
                if coupling_mode == 1:
                    uEa = c_EE * yEa - c_IE * yIa - theta_E + P + w01[c] * yEb
                    uEb = c_EE * yEb - c_IE * yIb - theta_E + P + w10[c] * yEa
                    cA = 0.0
                    cB = 0.0
                else:
                    uEa = c_EE * yEa - c_IE * yIa - theta_E + P
                    uEb = c_EE * yEb - c_IE * yIb - theta_E + P
                    sEa_t = 1.0 / (1.0 + exp(-uEa / sigma_sig))
                    sEb_t = 1.0 / (1.0 + exp(-uEb / sigma_sig))
                    cA = w01[c] * (sEa_t * (1.0 - sEa_t) / sigma_sig) * yEb / tf
                    cB = w10[c] * (sEb_t * (1.0 - sEb_t) / sigma_sig) * yEa / tf

                uIa = c_EI * yEa - c_II * yIa - theta_I
                uIb = c_EI * yEb - c_II * yIb - theta_I

                sEa = 1.0 / (1.0 + exp(-uEa / sigma_sig))
                sIa = 1.0 / (1.0 + exp(-uIa / sigma_sig))
                sEb = 1.0 / (1.0 + exp(-uEb / sigma_sig))
                sIb = 1.0 / (1.0 + exp(-uIb / sigma_sig))

                REa = min(1.0, max(0.0, REa + dt * ((-REa + sEa) / tf + cA + sq * np.random.standard_normal())))
                RIa = min(1.0, max(0.0, RIa + dt * ((-RIa + sIa) / tf + sq * np.random.standard_normal())))
                xEa += dt * (-xEa + REa) / tr_e
                yEa = min(1.0, max(0.0, yEa + dt * (-yEa + xEa) / td_e))
                xIa += dt * (-xIa + RIa) / tr_i
                yIa += dt * (-yIa + xIa) / td_i

                REb = min(1.0, max(0.0, REb + dt * ((-REb + sEb) / tf + cB + sq * np.random.standard_normal())))
                RIb = min(1.0, max(0.0, RIb + dt * ((-RIb + sIb) / tf + sq * np.random.standard_normal())))
                xEb += dt * (-xEb + REb) / tr_e
                yEb = min(1.0, max(0.0, yEb + dt * (-yEb + xEb) / td_e))
                xIb += dt * (-xIb + RIb) / tr_i
                yIb += dt * (-yIb + xIb) / td_i

                if step >= n_burn:
                    rec_step = step - n_burn
                    if prev < thr and yEa >= thr:
                        last_cross = rec_step
                        fired = False
                        if targets[c] < 0.0:
                            ph = np.random.random()
                    if (not np.isnan(targets[c])) and (not fired) and (rec_step - last_cross >= ph * period_steps) and (rec_step - last_cross < period_steps):
                        REa = min(1.0, max(0.0, REa + eps))
                        fired = True
                    prev = yEa
                    if (rec_step + 1) % ds_out == 0 and out_idx < n_out:
                        outA[m, c, out_idx] = yEa
                        outB[m, c, out_idx] = yEb
                        out_idx += 1
                else:
                    prev = yEa

    return outA, outB


# ---------------------------------------------------------------------------
# Waveform morphology, spectral, MVAR, and irreversibility estimators
# ---------------------------------------------------------------------------
def dskew_raw(y, dt_step):
    dy = np.diff(y) / dt_step
    sd = dy.std()
    if sd <= 0:
        return np.nan
    return float(np.mean((dy - dy.mean()) ** 3) / (sd ** 3))


def dskew_exact_cycles(y, dt_step):
    """Trim signal to exact integer cycles between upward mean-crossings before skewness."""
    ym = y - y.mean()
    up = np.where((ym[:-1] < 0.0) & (ym[1:] >= 0.0))[0]
    if up.size < 2:
        return dskew_raw(y, dt_step)
    seg = y[up[0]:up[-1]]
    return dskew_raw(seg, dt_step)


def wf_features_exact(y, dt_step=dt, min_peak_dist_s=0.04):
    """Extract cycle-by-cycle rise/decay, A2D, P2T, frequency, amplitude, and derivative skewness."""
    ym = y - y.mean()
    amp_sd = ym.std() or np.finfo(float).eps
    mpd = max(1, int(round(min_peak_dist_s / dt_step)))
    pk, _ = find_peaks(ym, distance=mpd, prominence=0.25 * amp_sd)
    tr, _ = find_peaks(-ym, distance=mpd, prominence=0.25 * amp_sd)
    rises, decays, p2ts = [], [], []
    for p in pk:
        prev = tr[tr < p]
        nxt = tr[tr > p]
        if prev.size and nxt.size:
            t_tr0, t_tr1 = int(prev[-1]), int(nxt[0])
            rises.append((p - t_tr0) * dt_step)
            decays.append((t_tr1 - p) * dt_step)
            # Peak-to-trough ratio: position of descending zero crossing in [peak, next trough] or cycle
            seg = ym[p:t_tr1 + 1]
            dz = np.where((seg[:-1] >= 0.0) & (seg[1:] < 0.0))[0]
            if dz.size:
                frac = (p + dz[0] - t_tr0) / float(t_tr1 - t_tr0)
                p2ts.append(frac)
    if not rises:
        return dict(rise=np.nan, decay=np.nan, rdsym=np.nan, p2t=np.nan,
                    freq=np.nan, amp=float(np.ptp(y)), dsk_raw=dskew_raw(y, dt_step),
                    dsk_exact=dskew_exact_cycles(y, dt_step))
    rt = float(np.median(rises))
    dc = float(np.median(decays))
    return dict(
        rise=rt,
        decay=dc,
        rdsym=rt / (rt + dc),
        p2t=float(np.median(p2ts)) if p2ts else np.nan,
        freq=1.0 / (rt + dc),
        amp=float(np.ptp(y)),
        dsk_raw=dskew_raw(y, dt_step),
        dsk_exact=dskew_exact_cycles(y, dt_step),
    )


def pooled_spectra(yA, yB, fs_val, nperseg, noverlap):
    """Compute ensemble-pooled coherence and imaginary coherency across M realizations."""
    Pxx = 0.0
    Pyy = 0.0
    Pxy = 0.0
    fw = None
    M = yA.shape[0]
    for m in range(M):
        fw, pxx = welch(yA[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        _, pyy = welch(yB[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        _, pxy = csd(yA[m], yB[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        Pxx = Pxx + pxx
        Pyy = Pyy + pyy
        Pxy = Pxy + np.conj(pxy)
    den = np.sqrt(Pxx * Pyy)
    coh = np.abs(Pxy) / den
    icoh_signed = np.imag(Pxy) / den
    return fw, coh, icoh_signed, np.abs(icoh_signed)


def per_realisation_spectra(yA, yB, fs_val, nperseg, noverlap):
    """Compute per-realization spectra arrays (M, nfreq) for bootstrapping or bias checks."""
    Pxx_l, Pyy_l, Pxy_l = [], [], []
    fw = None
    for m in range(yA.shape[0]):
        fw, pxx = welch(yA[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        _, pyy = welch(yB[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        _, pxy = csd(yA[m], yB[m], fs=fs_val, window='hann', nperseg=nperseg, noverlap=noverlap)
        Pxx_l.append(pxx)
        Pyy_l.append(pyy)
        Pxy_l.append(np.conj(pxy))
    return fw, np.asarray(Pxx_l), np.asarray(Pyy_l), np.asarray(Pxy_l)


def reversibility_deco(signals, lag, mode='all', W=None):
    """INSIDEOUT forward-vs-reversed shifted correlation irreversibility.

    mode:
        'all': average over all D^2 entries (matching figure_2.py / figure_3.py).
        'offdiag': average over all D*(D-1) off-diagonal pairs.
        'connected': average over ordered pairs (i, j), i != j, where W[i, j] > 0 or W[j, i] > 0.
    """
    signals = signals - signals.mean(axis=1, keepdims=True)
    sd = signals.std(axis=1, keepdims=True)
    sd[sd < np.finfo(float).eps] = np.finfo(float).eps
    signals = signals / sd
    D = signals.shape[0]
    forward = signals[:, :-lag] @ signals[:, lag:].T / (signals.shape[1] - lag)
    forward = np.clip(forward, -0.999999, 0.999999)
    transformed = -0.5 * np.log(1.0 - forward ** 2)
    diff2 = (transformed - transformed.T) ** 2
    if mode == 'all':
        return float(np.mean(diff2))
    elif mode == 'offdiag':
        mask = ~np.eye(D, dtype=bool)
        return float(np.mean(diff2[mask]))
    elif mode == 'connected':
        if W is None:
            raise ValueError("W must be provided for mode='connected'")
        mask = ((W > 0) | (W.T > 0)) & (~np.eye(D, dtype=bool))
        return float(np.mean(diff2[mask]))
    else:
        raise ValueError(f'Unknown mode: {mode}')


def fit_var(X, p):
    n, T = X.shape
    Z = np.vstack([X[:, p - k:T - k] for k in range(1, p + 1)])
    Y = X[:, p:]
    B, *_ = np.linalg.lstsq(Z.T, Y.T, rcond=None)
    B = B.T
    resid = Y - B @ Z
    Sigma = np.cov(resid)
    return [B[:, (k - 1) * n:k * n] for k in range(1, p + 1)], Sigma


def var_pdc(Aks, Sigma, f_vec, dt_samp, i_src, i_tgt):
    n = Aks[0].shape[0]
    sig2 = np.diag(Sigma).real
    out = np.empty(f_vec.size)
    for k, f in enumerate(f_vec):
        Af = np.eye(n, dtype=complex)
        for lag, Ak in enumerate(Aks, start=1):
            Af -= Ak * np.exp(-1j * 2.0 * np.pi * f * lag * dt_samp)
        col = np.abs(Af[:, i_src]) ** 2 / sig2
        out[k] = (np.abs(Af[i_tgt, i_src]) ** 2 / sig2[i_tgt]) / col.sum()
    return out


def exact_symmetric_weights(base, kappa=KAPPA):
    sym = (base + base.T) / 2.0

    def residual(x):
        scale = np.exp(x)
        return scale * (sym @ scale) - kappa

    with np.errstate(over='ignore', invalid='ignore'):
        fit = root(residual, np.zeros(sym.shape[0]), method='hybr')
        if not fit.success or np.max(np.abs(residual(fit.x))) > 1e-9:
            return None
        scale = np.exp(fit.x)
    weights = scale[:, None] * sym * scale[None, :]
    if not np.allclose(weights, weights.T, atol=1e-12):
        return None
    if not np.allclose(weights.sum(axis=1), kappa, atol=1e-9):
        return None
    return weights


def directed_weights(base, kappa=KAPPA):
    totals = base.sum(axis=1, keepdims=True)
    return kappa * base / totals


def weighted_reciprocity(weights):
    return float(np.minimum(weights, weights.T).sum() / weights.sum())


def network_pairs(size, n_rep, base_rng, kappa=KAPPA):
    symmetric = []
    directed = []
    attempts = 0
    while len(symmetric) < n_rep:
        attempts += 1
        if attempts > 30 * n_rep:
            raise RuntimeError(f'Could not construct {n_rep} balanced networks for N={size}')
        base = base_rng.random((size, size)) * (base_rng.random((size, size)) < 0.5)
        np.fill_diagonal(base, 0.0)
        if np.any(base.sum(axis=1) == 0):
            continue
        exact = exact_symmetric_weights(base, kappa=kappa)
        if exact is None:
            continue
        symmetric.append(exact)
        directed.append(directed_weights(base, kappa=kappa))
    return symmetric, directed
