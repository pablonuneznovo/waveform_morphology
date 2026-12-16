import os
import sys
from math import exp
import numpy as np
from numba import njit, prange
from scipy.signal import welch, csd, find_peaks
from matplotlib.colors import LinearSegmentedColormap
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

_LIB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import model_core as _mc

NPG_COLORS = {'red': '#E64B35', 'teal': '#4DBBD5', 'green': '#00A087', 'navy': '#3C5488', 'salmon': '#F39B7F', 'lavender': '#8491B4', 'yellow': '#FED439', 'purple': '#7E6148', 'gray': '#8C8C8C', 'lightgray': '#E5E5E5'}
NPG_PALETTE = [NPG_COLORS['red'], NPG_COLORS['teal'], NPG_COLORS['green'], NPG_COLORS['navy'], NPG_COLORS['salmon'], NPG_COLORS['lavender'], NPG_COLORS['yellow'], NPG_COLORS['purple']]


def td_ramp(n):
    cmap = LinearSegmentedColormap.from_list('npg_sequential', ['#FFFFFF', NPG_COLORS['navy']], N=256)
    return cmap(np.linspace(0.35, 0.95, n))

NN_RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica Neue', 'Helvetica', 'Arial', 'DejaVu Sans'], 'font.size': 7, 'axes.linewidth': 0.5, 'axes.labelsize': 8, 'axes.labelpad': 3, 'axes.titlesize': 8, 'axes.titlepad': 4, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.prop_cycle': mpl.cycler(color=NPG_PALETTE), 'xtick.major.size': 3, 'xtick.minor.size': 1.5, 'xtick.major.width': 0.5, 'xtick.minor.width': 0.5, 'xtick.direction': 'in', 'xtick.labelsize': 7, 'xtick.major.pad': 2, 'ytick.major.size': 3, 'ytick.minor.size': 1.5, 'ytick.major.width': 0.5, 'ytick.minor.width': 0.5, 'ytick.direction': 'in', 'ytick.labelsize': 7, 'ytick.major.pad': 2, 'lines.linewidth': 1.0, 'lines.markersize': 4, 'legend.fontsize': 7, 'legend.frameon': False, 'legend.handlelength': 1.2, 'legend.handletextpad': 0.4, 'legend.labelspacing': 0.3, 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'image.cmap': 'RdBu_r'}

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

def panel_label(ax, label, x=-0.18, y=1.05):
    ax.text(x, y, str(label), transform=ax.transAxes, fontsize=9, fontweight='bold', va='top', ha='right')

def save_figure(fig, path_stem, formats=('pdf', 'tiff'), dpi=300):
    os.makedirs(os.path.dirname(path_stem) if os.path.dirname(path_stem) else '.', exist_ok=True)
    for fmt in formats:
        out = f'{path_stem}.{fmt}'
        kwargs = dict(dpi=dpi, bbox_inches='tight', pad_inches=0.02)
        if fmt == 'tiff':
            kwargs['pil_kwargs'] = {'compression': 'tiff_lzw'}
        fig.savefig(out, format=fmt, **kwargs)
        print(f'Saved: {out}')

C_DIR = NPG_COLORS['red']
C_SYM = NPG_COLORS['navy']
C_MORPH = NPG_COLORS['teal']
C_FAST = NPG_COLORS['green']
C_BASE = NPG_COLORS['gray']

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
NF = 3000
f_vec = np.linspace(0.1, 30, NF)
w_vec = 2 * np.pi * f_vec

def fp_newton(P, thE=theta_E, thI=theta_I, sg=sigma_sig, n_iter=80):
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

def scan_bif(sg, thE, thI, trE, tdE, trI, tdI, P_max, tf=tau_fast):
    Ps = np.linspace(0, P_max, 250)
    mRc = np.full(Ps.size, np.nan)
    fc = np.full(Ps.size, np.nan)
    for k, Pk in enumerate(Ps):
        _, _, gE, gI = fp_newton(Pk, thE, thI, sg)
        J = np.zeros((6, 6))
        J[0, 0] = -1 / tf; J[0, 3] = gE * c_EE / tf; J[0, 5] = -gE * c_IE / tf
        J[1, 1] = -1 / tf; J[1, 3] = gI * c_EI / tf; J[1, 5] = -gI * c_II / tf
        J[2, 0] = 1 / trE; J[2, 2] = -1 / trE
        J[3, 2] = 1 / tdE; J[3, 3] = -1 / tdE
        J[4, 1] = 1 / trI; J[4, 4] = -1 / trI
        J[5, 4] = 1 / tdI; J[5, 5] = -1 / tdI
        ev = np.linalg.eigvals(J)
        cx = ev[(np.abs(ev.imag) > 1e-06) & (ev.imag > 0)]
        if cx.size:
            idx = np.argmax(cx.real)
            mRc[k] = cx[idx].real
            fc[k] = cx[idx].imag / (2 * np.pi)
    cross = np.where((mRc[:-1] < 0) & (mRc[1:] > 0))[0]
    if cross.size:
        return (Ps[cross[0]], fc[cross[0]])
    return (np.nan, np.nan)

def sim_node(trE, tdE, trI, tdI, P, T, tf=tau_fast):
    N = int(round(T / dt))
    RE = RI = xE = yE = xI = yI = 0.5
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

@njit(parallel=True)
def _sim_two_dir_ens_nb(M, trE, tdE, trI, tdI, P, kAB, kBA, T, D, burn_in, seed):
    n_burn = int(round(burn_in / dt))
    N = int(round(T / dt))
    n_tot = n_burn + N
    sq = np.sqrt(2.0 * D / dt)
    yA = np.empty((M, N))
    yB = np.empty((M, N))
    for m in prange(M):
        np.random.seed(seed + m)
        REa = RIa = xEa = yEa = xIa = yIa = 0.5
        REb = RIb = xEb = yEb = xIb = yIb = 0.5
        for n in range(n_tot):
            uEA = c_EE * yEa - c_IE * yIa - theta_E + P
            uIA = c_EI * yEa - c_II * yIa - theta_I
            uEB = c_EE * yEb - c_IE * yIb - theta_E + P
            uIB = c_EI * yEb - c_II * yIb - theta_I
            sEA = 1.0 / (1.0 + exp(-uEA / sigma_sig))
            sIA = 1.0 / (1.0 + exp(-uIA / sigma_sig))
            sEB = 1.0 / (1.0 + exp(-uEB / sigma_sig))
            sIB = 1.0 / (1.0 + exp(-uIB / sigma_sig))
            cA = kAB / tau_fast * (sEA * (1.0 - sEA) / sigma_sig) * yEb
            cB = kBA / tau_fast * (sEB * (1.0 - sEB) / sigma_sig) * yEa
            REa = min(1.0, max(0.0, REa + dt * ((-REa + sEA) / tau_fast + cA + sq * np.random.standard_normal())))
            RIa = min(1.0, max(0.0, RIa + dt * ((-RIa + sIA) / tau_fast + sq * np.random.standard_normal())))
            xEa += dt * (-xEa + REa) / trE
            yEa = min(1.0, max(0.0, yEa + dt * (-yEa + xEa) / tdE))
            xIa += dt * (-xIa + RIa) / trI
            yIa += dt * (-yIa + xIa) / tdI

            REb = min(1.0, max(0.0, REb + dt * ((-REb + sEB) / tau_fast + cB + sq * np.random.standard_normal())))
            RIb = min(1.0, max(0.0, RIb + dt * ((-RIb + sIB) / tau_fast + sq * np.random.standard_normal())))
            xEb += dt * (-xEb + REb) / trE
            yEb = min(1.0, max(0.0, yEb + dt * (-yEb + xEb) / tdE))
            xIb += dt * (-xIb + RIb) / trI
            yIb += dt * (-yIb + xIb) / tdI
            if n >= n_burn:
                yA[m, n - n_burn] = yEa
                yB[m, n - n_burn] = yEb
    return (yA, yB)

_SEED_CTR = 1300

def sim_two_dir_ens(M, trE, tdE, trI, tdI, P, kAB, kBA, T, D, burn_in=10.0, seed=None):
    global _SEED_CTR
    if seed is None:
        _SEED_CTR += 100
        seed = _SEED_CTR
    return _sim_two_dir_ens_nb(M, float(trE), float(tdE), float(trI), float(tdI), float(P), float(kAB), float(kBA), float(T), float(D), float(burn_in), int(seed))

def dskew(y):
    ym = y - y.mean()
    up = np.where((ym[:-1] < 0) & (ym[1:] >= 0))[0]
    seg = y[up[0]:up[-1]] if up.size >= 2 else y
    dyv = np.diff(seg) / dt
    sd = dyv.std()
    return float(np.mean((dyv - dyv.mean()) ** 3) / sd ** 3) if sd > 0 else np.nan

def wf_features(y):
    y = y - y.mean()
    amp = y.std() or np.finfo(float).eps
    mpd = int(round(0.04 / dt))
    pk, _ = find_peaks(y, distance=mpd, prominence=0.3 * amp)
    tr, _ = find_peaks(-y, distance=mpd, prominence=0.3 * amp)
    rises, decays = ([], [])
    for p in pk:
        prev = tr[tr < p]
        nxt = tr[tr > p]
        if prev.size and nxt.size:
            rises.append((p - prev[-1]) * dt)
            decays.append((nxt[0] - p) * dt)
    if not rises:
        raise ValueError('No valid rise and decay times were detected.')
    rt, dc = (np.median(rises), np.median(decays))
    return dict(rise=rt, decay=dc, rdsym=rt / (rt + dc), dsk=dskew(y))

def one_cycle(y):
    ny = len(y)
    yy = y - np.mean(y[ny // 2:])
    zc = np.where((yy[:-1] < 0) & (yy[1:] >= 0))[0]
    zc = zc[zc > ny // 2]
    if zc.size < 2:
        raise ValueError('Fewer than two waveform cycles were detected.')
    seg = y[zc[-2]:zc[-1]]
    p = np.linspace(0, 1, seg.size)
    ph = np.linspace(0, 1, 200)
    return (ph, np.interp(ph, p, seg))

def twonode_spec(w, trE, tdE, trI, tdI, gE, gI, kAB, kBA):
    n = w.size
    coh = np.empty(n)
    icoh = np.empty(n)
    for k in range(n):
        wk = w[k]
        HE = 1 / ((1 + 1j * wk * trE) * (1 + 1j * wk * tdE))
        HI = 1 / ((1 + 1j * wk * trI) * (1 + 1j * wk * tdI))
        a = 1 + 1j * wk * tau_fast - gE * c_EE * HE
        b = gE * c_IE * HI
        c = -gI * c_EI * HE
        d = 1 + 1j * wk * tau_fast + gI * c_II * HI
        M = np.array([[a, b, -gE * kAB * HE, 0], [c, d, 0, 0], [-gE * kBA * HE, 0, a, b], [0, 0, c, d]], dtype=complex)
        G = np.linalg.inv(M)
        Sm = G @ G.conj().T
        den = np.sqrt(Sm[0, 0].real * Sm[2, 2].real)
        coh[k] = abs(Sm[0, 2]) / den
        icoh[k] = Sm[0, 2].imag / den
    return (coh, icoh)

def pdc2(w, trE, tdE, gE, kAB, kBA, gI=None, trI=tau_r_I, tdI=tau_d_I):
    """Exact Schur-complement gPDC retaining inhibitory E-I feedback loop."""
    HE = 1 / ((1 + 1j * w * trE) * (1 + 1j * w * tdE))
    a = 1 + 1j * w * tau_fast - gE * c_EE * HE
    if gI is not None and gI != 0.0:
        HI = 1 / ((1 + 1j * w * trI) * (1 + 1j * w * tdI))
        b = gE * c_IE * HI
        c = -gI * c_EI * HE
        d = 1 + 1j * w * tau_fast + gI * c_II * HI
        a = a - (b * c) / d
    As = abs(a)
    ABA = abs(gE * kBA * HE)
    AAB = abs(gE * kAB * HE)
    pdc_AB = ABA ** 2 / (As ** 2 + ABA ** 2)
    pdc_BA = AAB ** 2 / (As ** 2 + AAB ** 2)
    return (pdc_AB, pdc_BA)

def reversibility_deco(X, T):
    X = X - X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd < np.finfo(float).eps] = np.finfo(float).eps
    X = X / sd
    Xr = X[:, ::-1]
    Dn = X.shape[0]
    Cf = np.empty((Dn, Dn))
    Cr = np.empty((Dn, Dn))
    for i in range(Dn):
        for j in range(Dn):
            Cf[i, j] = np.mean(X[i, :-T] * X[j, T:])
            Cr[i, j] = np.mean(Xr[i, :-T] * Xr[j, T:])
    Cf = np.clip(Cf, -0.999999, 0.999999)
    Cr = np.clip(Cr, -0.999999, 0.999999)
    FSf = -0.5 * np.log(1 - Cf ** 2)
    FSr = -0.5 * np.log(1 - Cr ** 2)
    return np.mean((FSf - FSr) ** 2)

def fit_var(X, p):
    n, T = X.shape
    Z = np.vstack([X[:, p - k:T - k] for k in range(1, p + 1)])
    Y = X[:, p:]
    B, *_ = np.linalg.lstsq(Z.T, Y.T, rcond=None)
    B = B.T
    resid = Y - B @ Z
    Sigma = np.cov(resid)
    return [B[:, (k - 1) * n:k * n] for k in range(1, p + 1)], Sigma

def var_pdc(Aks, Sigma, f_mvar, dt_mvar, i_src, i_tgt):
    n = Aks[0].shape[0]
    sig2 = np.diag(Sigma).real
    out = np.empty(f_mvar.size)
    for k, f in enumerate(f_mvar):
        Af = np.eye(n, dtype=complex)
        for lag, Ak in enumerate(Aks, start=1):
            Af -= Ak * np.exp(-1j * 2 * np.pi * f * lag * dt_mvar)
        col = np.abs(Af[:, i_src]) ** 2 / sig2
        out[k] = (np.abs(Af[i_tgt, i_src]) ** 2 / sig2[i_tgt]) / col.sum()
    return out

def ensemble_spectra(yA, yB, winC, ovC):
    Pxx = Pyy = Pxy = 0.0
    for m in range(yA.shape[0]):
        fw, pxx = welch(yA[m], fs=fs, window='hann', nperseg=winC, noverlap=ovC)
        _, pyy = welch(yB[m], fs=fs, window='hann', nperseg=winC, noverlap=ovC)
        _, pxy = csd(yA[m], yB[m], fs=fs, window='hann', nperseg=winC, noverlap=ovC)
        Pxx = Pxx + pxx
        Pyy = Pyy + pyy
        Pxy = Pxy + np.conj(pxy)
    coh = np.abs(Pxy) / np.sqrt(Pxx * Pyy)
    icoh = np.imag(Pxy) / np.sqrt(Pxx * Pyy)
    return (fw, coh, icoh)

def smooth(v, n=5):
    return np.convolve(v, np.ones(n) / n, mode='same')

P_hopf, f_hopf = scan_bif(sigma_sig, theta_E, theta_I, tau_r_E, tau_d_E, tau_r_I, tau_d_I, 6)
mph = 1.8

def simulate_morphology():
    td_ex = np.array([0.015, 0.025, 0.033, 0.04])
    td_sw = np.linspace(0.012, 0.042, 12)
    tr_ex = 0.003
    cyc = []
    for td in td_ex:
        Ph, fhj = scan_bif(sigma_sig, theta_E, theta_I, tr_ex, td, tau_r_I, tau_d_I, 6)
        if np.isnan(Ph) or fhj < 2.5 or fhj > 7:
            Ph = P_hopf
        y = sim_node(tr_ex, td, tau_r_I, tau_d_I, Ph + mph, 8)
        ph, wc = one_cycle(y)
        cyc.append((wc - wc.min()) / (wc.max() - wc.min()))
    rise = np.full(td_sw.size, np.nan)
    dec = np.full(td_sw.size, np.nan)
    rds = np.full(td_sw.size, np.nan)
    dsk = np.full(td_sw.size, np.nan)
    for k, td in enumerate(td_sw):
        Ph, fhk = scan_bif(sigma_sig, theta_E, theta_I, tr_ex, td, tau_r_I, tau_d_I, 6)
        if np.isnan(Ph) or fhk < 2.5 or fhk > 7:
            Ph = P_hopf
        y = sim_node(tr_ex, td, tau_r_I, tau_d_I, Ph + mph, 8)
        F = wf_features(y[-int(5 / dt):])
        rise[k] = F['rise'] * 1000.0
        dec[k] = F['decay'] * 1000.0
        rds[k] = F['rdsym']
        dsk[k] = F['dsk']
    ph = np.linspace(0, 1, 200)
    return dict(td_ex=td_ex, td_sw=td_sw, ph=ph, cyc=np.array(cyc), rise=rise, dec=dec, rds=rds, dsk=dsk)

def simulate_connectivity():
    kappa = 0.5
    kHalf = kappa / 2
    P_val = P_hopf - 0.3
    _, _, gEv, gIv = fp_newton(P_val)
    coh_sym, ic_sym = twonode_spec(w_vec, tau_r_E, tau_d_E, tau_r_I, tau_d_I, gEv, gIv, kHalf, kHalf)
    coh_dir, ic_dir = twonode_spec(w_vec, tau_r_E, tau_d_E, tau_r_I, tau_d_I, gEv, gIv, 0, kappa)
    M_ens = 30
    T_c = 80
    D_c = 0.0008
    winC = int(round(4 / dt))
    ovC = winC // 2
    yAd, yBd = sim_two_dir_ens(M_ens, tau_r_E, tau_d_E, tau_r_I, tau_d_I, P_val, 0, kappa, T_c, D_c, burn_in=10.0, seed=2101)
    yAs, yBs = sim_two_dir_ens(M_ens, tau_r_E, tau_d_E, tau_r_I, tau_d_I, P_val, kHalf, kHalf, T_c, D_c, burn_in=10.0, seed=2201)
    fw, coh_sd, ic_sd = ensemble_spectra(yAd, yBd, winC, ovC)
    _, coh_ss, ic_ss = ensemble_spectra(yAs, yBs, winC, ovC)
    pdc_AB = np.empty(f_vec.size)
    pdc_BA = np.empty(f_vec.size)
    pdc_AB_sym = np.empty(f_vec.size)
    pdc_BA_sym = np.empty(f_vec.size)
    for k in range(f_vec.size):
        pdc_AB[k], pdc_BA[k] = pdc2(w_vec[k], tau_r_E, tau_d_E, gEv, 0, kappa, gI=gIv)
        pdc_AB_sym[k], pdc_BA_sym[k] = pdc2(w_vec[k], tau_r_E, tau_d_E, gEv, kHalf, kHalf, gI=gIv)

    # Fast synapse (tau_d = 15 ms) analytical and empirical comparison at matched subcritical margin
    Ph_f, _ = scan_bif(sigma_sig, theta_E, theta_I, tau_r_E, 0.015, tau_r_I, tau_d_I, 6)
    _, _, gEf, gIf = fp_newton(Ph_f - 0.3)
    coh_fast, ic_fast = twonode_spec(w_vec, tau_r_E, 0.015, tau_r_I, tau_d_I, gEf, gIf, 0, kappa)
    pdc_AB_fast = np.array([pdc2(w_vec[k], tau_r_E, 0.015, gEf, 0, kappa, gI=gIf, tdI=tau_d_I)[0] for k in range(f_vec.size)])
    yAf, yBf = sim_two_dir_ens(M_ens, tau_r_E, 0.015, tau_r_I, tau_d_I, Ph_f - 0.3, 0, kappa, T_c, D_c, burn_in=10.0, seed=2251)
    _, coh_sf, ic_sf = ensemble_spectra(yAf, yBf, winC, ovC)

    ds_mvar = 20
    dt_mvar = dt * ds_mvar
    p_mvar = 20
    f_mvar = np.linspace(0.5, 20.0, 60)
    mvar_ab_d, mvar_ba_d, mvar_ab_s, mvar_ab_f = [], [], [], []
    for m in range(M_ens):
        Xd = np.vstack([yAd[m, ::ds_mvar], yBd[m, ::ds_mvar]])
        Xd = Xd - Xd.mean(axis=1, keepdims=True)
        Aks_d, Sig_d = fit_var(Xd, p_mvar)
        mvar_ab_d.append(var_pdc(Aks_d, Sig_d, f_mvar, dt_mvar, 0, 1))
        mvar_ba_d.append(var_pdc(Aks_d, Sig_d, f_mvar, dt_mvar, 1, 0))
        Xs = np.vstack([yAs[m, ::ds_mvar], yBs[m, ::ds_mvar]])
        Xs = Xs - Xs.mean(axis=1, keepdims=True)
        Aks_s, Sig_s = fit_var(Xs, p_mvar)
        mvar_ab_s.append(var_pdc(Aks_s, Sig_s, f_mvar, dt_mvar, 0, 1))
        Xf = np.vstack([yAf[m, ::ds_mvar], yBf[m, ::ds_mvar]])
        Xf = Xf - Xf.mean(axis=1, keepdims=True)
        Aks_f, Sig_f = fit_var(Xf, p_mvar)
        mvar_ab_f.append(var_pdc(Aks_f, Sig_f, f_mvar, dt_mvar, 0, 1))

    return dict(f_vec=f_vec, coh_sym=coh_sym, ic_sym=ic_sym, coh_dir=coh_dir, ic_dir=ic_dir, coh_fast=coh_fast, ic_fast=ic_fast, pdc_AB_fast=pdc_AB_fast, coh_sf=coh_sf, ic_sf=ic_sf, fw=fw, coh_sd=coh_sd, ic_sd=ic_sd, coh_ss=coh_ss, ic_ss=ic_ss, pdc_AB=pdc_AB, pdc_BA=pdc_BA, pdc_AB_sym=pdc_AB_sym, pdc_BA_sym=pdc_BA_sym, f_mvar=f_mvar, pdc_AB_mvar=np.mean(mvar_ab_d, axis=0), pdc_BA_mvar=np.mean(mvar_ba_d, axis=0), pdc_sym_mvar=np.mean(mvar_ab_s, axis=0), pdc_AB_mvar_fast=np.mean(mvar_ab_f, axis=0))

def _phase_rand(x, rng):
    n = x.size
    X = np.fft.rfft(x)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, X.size))
    ph[0] = 1.0
    if n % 2 == 0:
        ph[-1] = 1.0
    return np.fft.irfft(X * ph, n=n)

def simulate_frequency_bands():
    bands = [(1.0, 'theta (~4 Hz)'), (0.5, '~9 Hz'), (0.25, '~17 Hz'), (0.125, '~34 Hz')]
    mgrid = np.linspace(0.35, 1.1, 9)
    labels, X, Y = ([], [], [])
    for c, lbl in bands:
        xs, ys = ([], [])
        for m in mgrid:
            tf = tau_fast * c
            trE = tau_r_E * c
            tdE = tau_d_E * c * m
            trI = tau_r_I * c
            tdI = tau_d_I * c
            Ph, fh = scan_bif(sigma_sig, theta_E, theta_I, trE, tdE, trI, tdI, 6, tf)
            if np.isnan(Ph) or not 0.5 < fh * c / max(f_hopf, 1e-09) < 1.9:
                continue
            T = min(12.0, max(4.0, 45.0 / fh))
            y = sim_node(trE, tdE, trI, tdI, Ph + mph, T, tf)
            xs.append(2 * np.pi * fh * tdE)
            ys.append(dskew(y[int(min(1.5, T * 0.2) / dt):]))
        labels.append(lbl)
        X.append(np.array(xs))
        Y.append(np.array(ys))
    return dict(labels=np.array(labels, dtype=object), X=np.array(X, dtype=object), Y=np.array(Y, dtype=object))

def simulate_pair_irreversibility():
    kappa = 0.5
    kHalf = kappa / 2
    td_b = np.linspace(0.018, 0.042, 6)
    T_b = 45
    D_b = 0.0008
    nRepB = 30
    Isym_reps = np.empty((td_b.size, nRepB))
    Idir_reps = np.empty((td_b.size, nRepB))
    Inull = np.empty(td_b.size)
    rng_s = np.random.default_rng(7)
    n_surr = 40
    for k, td in enumerate(td_b):
        print(f'Bivariate irreversibility: decay {td * 1000:.1f} ms', flush=True)
        PhB, fhk = scan_bif(sigma_sig, theta_E, theta_I, tau_r_E, td, tau_r_I, tau_d_I, 6)
        if np.isnan(PhB) or fhk < 2 or fhk > 7:
            PhB, fhk = (P_hopf, f_hopf)
        Pp = PhB + 0.8
        Tk = max(1, int(round(1 / (4 * max(fhk, 1)) / dt_s)))
        yAs, yBs = sim_two_dir_ens(nRepB, tau_r_E, td, tau_r_I, tau_d_I, Pp, kHalf, kHalf, T_b, D_b, burn_in=10.0, seed=2300 + 10 * k)
        yAd, yBd = sim_two_dir_ens(nRepB, tau_r_E, td, tau_r_I, tau_d_I, Pp, 0, kappa, T_b, D_b, burn_in=10.0, seed=2400 + 10 * k)
        null_vals = []
        for m in range(nRepB):
            a = yAd[m, ::ds]
            b = yBd[m, ::ds]
            Isym_reps[k, m] = reversibility_deco(np.vstack([yAs[m, ::ds], yBs[m, ::ds]]), Tk)
            Idir_reps[k, m] = reversibility_deco(np.vstack([a, b]), Tk)
            for _ in range(n_surr):
                null_vals.append(reversibility_deco(np.vstack([_phase_rand(a, rng_s), _phase_rand(b, rng_s)]), Tk))
        Inull[k] = np.percentile(null_vals, 95)
        del yAs, yBs, yAd, yBd
    return dict(td_b=td_b, Isym=Isym_reps.mean(1), Idir=Idir_reps.mean(1), Isym_sem=Isym_reps.std(1, ddof=1) / np.sqrt(nRepB), Idir_sem=Idir_reps.std(1, ddof=1) / np.sqrt(nRepB), Inull=Inull)


def compute_identifiability_grid():
    """Compute 2-D peak |ImCoh| and local rise-decay symmetry map over (tau_dE, delta_kappa/kappa)."""
    td_grid = np.linspace(0.015, 0.040, 13)
    dk_grid = np.linspace(0.0, 1.0, 13)
    n_td = td_grid.size
    n_dk = dk_grid.size

    f_grid = np.linspace(0.5, 20.0, 800)
    w_grid = 2.0 * np.pi * f_grid

    peak_imcoh = np.zeros((n_dk, n_td))
    rdsym_mat = np.zeros((n_dk, n_td))
    burn_in = 10.0

    for j, tdE in enumerate(td_grid):
        Ph, fh = _mc.scan_bif(_mc.sigma_sig, _mc.theta_E, _mc.theta_I, _mc.tau_r_E, float(tdE), _mc.tau_r_I, _mc.tau_d_I, 6.0)
        P_sub = Ph - 0.30
        P_sup = Ph + 0.80
        _, _, gE_sub, gI_sub = _mc.fp_newton(P_sub)
        p_node = dict(trE=_mc.tau_r_E, tdE=float(tdE), trI=_mc.tau_r_I, tdI=_mc.tau_d_I, tf=_mc.tau_fast, gE=gE_sub, gI=gI_sub)

        for i, dk in enumerate(dk_grid):
            kBA = 0.5 * _mc.KAPPA * (1.0 + float(dk))
            kAB = 0.5 * _mc.KAPPA * (1.0 - float(dk))
            spec = _mc.twonode_linear_response(w_grid, p_node, p_node, kAB, kBA)
            peak_imcoh[i, j] = float(np.max(np.abs(spec["icoh_y"])))

            yA_det, _ = _mc.sim_pair_numba(
                1, _mc.tau_r_E, float(tdE), _mc.tau_r_E, float(tdE), _mc.tau_r_I, _mc.tau_d_I,
                P_sup, P_sup, kAB, kBA, 12.0, burn_in, 0.0, 0, 0, 0, 1,
            )
            wf = _mc.wf_features_exact(yA_det[0], dt_step=_mc.dt_s)
            rdsym_mat[i, j] = wf["rdsym"]

    return dict(
        td_ms=td_grid * 1000.0,
        dk_grid=dk_grid,
        peak_imcoh=peak_imcoh,
        rdsym_mat=rdsym_mat,
    )

ORIG_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_OUT = os.path.join(ORIG_DIR, 'figures')
SCHEMATICS = os.path.join(ORIG_DIR, 'abstracts')
SCHEM_SCALE = 0.75

def load_schematic(name):
    return plt.imread(os.path.join(SCHEMATICS, name))

def add_schematic_panel(fig, gs_slice, img, label='a'):
    ax = fig.add_subplot(gs_slice)
    ax.imshow(img, aspect='equal')
    ax.axis('off')
    panel_label(ax, label, x=-0.02, y=1.03)
    return ax

def schem_height(aspect, usable_w, scale=SCHEM_SCALE):
    return scale * usable_w / aspect

def two_part_gridspec(fig, total_h, schem_h, data_h, data_rows, data_cols, hspace=0.35, wspace=1.0):
    top_margin = 0.025 * total_h
    bottom_margin = 0.09 * total_h
    gap = 0.035 * total_h
    schem_top = 1 - top_margin / total_h
    schem_bottom = schem_top - schem_h / total_h
    data_top = schem_bottom - gap / total_h
    data_bottom = bottom_margin / total_h
    inset = 0.91 * (1 - SCHEM_SCALE) / 2
    gs_top = fig.add_gridspec(1, 6, left=0.07 + inset, right=0.98 - inset, top=schem_top, bottom=schem_bottom)
    gs_bot = fig.add_gridspec(data_rows, data_cols, left=0.07, right=0.98, top=data_top, bottom=data_bottom, hspace=hspace, wspace=wspace)
    return (gs_top, gs_bot)

def plot_figure(d, d1, db):
    img = load_schematic('Figure 2.png')
    aspect = img.shape[1] / img.shape[0]
    usable_w = FIG_WIDTH['double'] * 0.91
    schem_h = schem_height(aspect, usable_w)
    data_h = 4.1
    total_h = schem_h + data_h + 0.25
    fig = figure(width='double', height=total_h)
    gs_top, gs_bot = two_part_gridspec(fig, total_h, schem_h, data_h, data_rows=2, data_cols=3, hspace=0.4, wspace=0.5)
    add_schematic_panel(fig, gs_top[0, :], img, 'a')
    fw = d['fw']
    fmw = fw <= 20
    ax = fig.add_subplot(gs_bot[0, 0])
    ax.plot(d['f_vec'], d['coh_dir'], color=C_DIR, label='Theory, directed (35 ms)')
    ax.plot(fw[fmw], smooth(d['coh_sd'])[fmw], lw=0.7, color=C_DIR, label='Sim, directed (35 ms)')
    ax.plot(d['f_vec'], d['coh_fast'], '--', color=C_FAST, lw=1.1, label='Theory, directed (15 ms)')
    ax.plot(fw[fmw], smooth(d['coh_sf'])[fmw], lw=0.7, color=C_FAST, alpha=0.85, label='Sim, directed (15 ms)')
    ax.plot(d['f_vec'], d['coh_sym'], color=C_SYM, label='Theory, symmetric')
    ax.plot(fw[fmw], smooth(d['coh_ss'])[fmw], lw=0.7, color=C_SYM, label='Sim, symmetric')
    ax.set_xlim(0, 20)
    coh_top = max(0.15, float(d['coh_dir'][d['f_vec'] <= 20].max()), float(d['coh_fast'][d['f_vec'] <= 20].max()), float(smooth(d['coh_sd'])[fmw].max()), float(smooth(d['coh_sf'])[fmw].max()))
    ax.set_ylim(0, coh_top * 1.35)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Coherence')
    ax.legend(loc='upper right', fontsize=4.2)
    despine(ax)
    panel_label(ax, 'b')

    ax = fig.add_subplot(gs_bot[0, 1])
    ax.plot(d['f_vec'], d['ic_dir'], color=C_DIR, label='Theory, dir (35 ms)')
    ax.plot(fw[fmw], smooth(d['ic_sd'])[fmw], lw=0.7, color=C_DIR)
    ax.plot(d['f_vec'], d['ic_fast'], '--', color=C_FAST, lw=1.1, label='Theory, dir (15 ms)')
    ax.plot(fw[fmw], smooth(d['ic_sf'])[fmw], lw=0.7, color=C_FAST, alpha=0.85, label='Sim, dir (15 ms)')
    ax.plot(d['f_vec'], d['ic_sym'], color=C_SYM, label='Theory, sym')
    ax.plot(fw[fmw], smooth(d['ic_ss'])[fmw], lw=0.7, color=C_SYM)
    ax.axhline(0.0, ls=':', lw=0.5, color=C_BASE)
    ax.set_xlim(0, 20)
    ic_top = max(0.11, float(d['ic_dir'][d['f_vec'] <= 20].max()), float(d['ic_fast'][d['f_vec'] <= 20].max()), float(smooth(d['ic_sd'])[fmw].max()), float(smooth(d['ic_sf'])[fmw].max()))
    ic_bot = min(-0.035, float(smooth(d['ic_sf'])[fmw].min()) * 1.15, float(d['ic_fast'][d['f_vec'] <= 20].min()) * 1.15)
    ax.set_ylim(ic_bot, ic_top * 1.32)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Imaginary coherency')
    ax.legend(loc='upper right', fontsize=4.3)
    despine(ax)
    panel_label(ax, 'c')

    ax = fig.add_subplot(gs_bot[0, 2])
    ax.plot(d['f_vec'], d['pdc_AB'], color=C_DIR, label='Theory, dir A$\\rightarrow$B (35 ms)')
    ax.plot(d['f_vec'], d['pdc_AB_fast'], '--', color=C_FAST, lw=1.1, label='Theory, dir A$\\rightarrow$B (15 ms)')
    ax.plot(d['f_vec'], d['pdc_BA'], ':', color=C_DIR, lw=1, label='Theory, dir B$\\rightarrow$A')
    ax.plot(d['f_vec'], d['pdc_AB_sym'], color=C_SYM, label='Theory, sym')
    ax.plot(d['f_mvar'], d['pdc_AB_mvar'], 'o', color=C_DIR, ms=1.8, alpha=0.6, label='Sim MVAR, A$\\rightarrow$B (35 ms)')
    ax.plot(d['f_mvar'], d['pdc_AB_mvar_fast'], 'd', color=C_FAST, ms=1.8, alpha=0.65, label='Sim MVAR, A$\\rightarrow$B (15 ms)')
    ax.plot(d['f_mvar'], d['pdc_BA_mvar'], 's', color=C_DIR, ms=1.8, mfc='none', alpha=0.6, label='Sim MVAR, B$\\rightarrow$A')
    ax.plot(d['f_mvar'], d['pdc_sym_mvar'], '^', color=C_SYM, ms=1.8, alpha=0.55, label='Sim MVAR, sym')
    ax.set_xlim(0, 20)
    pdc_top = max(float(d['pdc_AB'][d['f_vec'] <= 20].max()), float(d['pdc_AB_fast'][d['f_vec'] <= 20].max()), float(d['pdc_AB_mvar'].max()), float(d['pdc_AB_mvar_fast'].max()))
    ax.set_ylim(-0.0005, pdc_top * 1.32)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Squared generalised PDC')
    ax.legend(loc='upper right', fontsize=4.0)
    despine(ax)
    panel_label(ax, 'd')
    ax = fig.add_subplot(gs_bot[1, 0])
    ax.plot(d1['td_sw'] * 1000.0, d1['dsk'], 'o-', color=C_MORPH)
    ax.set_ylim(0.1, 0.205)
    ax.set_xlabel('$\\tau_d$ (ms)')
    ax.set_ylabel('Derivative skewness')
    despine(ax)
    panel_label(ax, 'e')
    ax = fig.add_subplot(gs_bot[1, 1])
    d4 = d['bti']
    ax.plot(d4['td_b'] * 1000.0, d4['Inull'], ':', color=C_BASE, lw=1.2, label='surrogate null (95th pct)')
    ax.errorbar(d4['td_b'] * 1000.0, d4['Idir'], yerr=d4['Idir_sem'], fmt='o-', capsize=2, color=C_DIR, label='Directed A$\\rightarrow$B')
    ax.errorbar(d4['td_b'] * 1000.0, d4['Isym'], yerr=d4['Isym_sem'], fmt='s-', capsize=2, color=C_SYM, label='Symmetric')
    ax.axhline(0.0, ls=':', lw=0.5, color=C_BASE)
    ymax = max((d4['Idir'] + d4['Idir_sem']).max(), (d4['Isym'] + d4['Isym_sem']).max(), d4['Inull'].max())
    ax.set_ylim(-0.06, ymax * 1.25)
    ax.set_xlabel('$\\tau_d$ (ms)')
    ax.set_ylabel('Bivariate irreversibility')
    ax.legend(loc='upper left', fontsize=5)
    despine(ax)
    panel_label(ax, 'f')
    ax = fig.add_subplot(gs_bot[1, 2])
    cols = NPG_PALETTE[:4]
    for lbl, xs, ys, col in zip(db['labels'], db['X'], db['Y'], cols):
        ax.plot(xs, ys, 'o-', color=col, markersize=3.5, label=str(lbl))
    ax.set_ylim(0.105, 0.215)
    ax.set_xlabel('$\\omega\\,\\tau_d$')
    ax.set_ylabel('Derivative skewness')
    ax.legend(title='band', loc='upper right', fontsize=5, title_fontsize=5)
    despine(ax)
    panel_label(ax, 'g')
    save_figure(fig, os.path.join(FIGURES_OUT, 'fig2'), formats=['png', 'svg'], dpi=600)
    plt.close(fig)

set_style()

if __name__ == '__main__':
    morphology = simulate_morphology()
    connectivity = simulate_connectivity()
    connectivity['bti'] = simulate_pair_irreversibility()
    bands = simulate_frequency_bands()
    plot_figure(connectivity, morphology, bands)
