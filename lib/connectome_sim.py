"""Empirical 90-region AAL connectome simulation and spectral/irreversibility helpers."""

from math import exp
import os
import sys
import numpy as np
from numba import njit, prange

LIB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(LIB_DIR)
DATA_DIR = os.path.join(REPO_DIR, "data")
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import model_core as mc  # noqa: E402

SC_MAT_PATH = os.path.join(DATA_DIR, "SC_AAL90.mat")
AAL_LABELS_PATH = os.path.join(DATA_DIR, "AAL_labels.mat")


def load_aal90_connectome(mean_strength=mc.KAPPA):
    """Load the empirical 90-region AAL structural connectome in symmetric order."""
    import scipy.io as sio

    C = sio.loadmat(SC_MAT_PATH)["C"].astype(np.float64)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 0.0)
    scale = float(mean_strength) / float(np.mean(C.sum(axis=1)))
    W = C * scale
    raw_labels = [str(x).strip() for x in sio.loadmat(AAL_LABELS_PATH)["label90"]]
    id_order = list(range(0, 90, 2)) + list(range(89, -1, -2))
    labels = [raw_labels[i] for i in id_order]
    return W, labels


@njit(parallel=True)
def sim_network_hetero_nb(
    W,
    trE_vec,
    tdE_vec,
    trI_vec,
    tdI_vec,
    P_vec,
    T_sim,
    burn_in,
    D,
    n_rep,
    seed,
    coupling_mode=0,
    tf=0.005,
    ds_out=10,
):
    """Simulate n_rep realisations of a heterogeneous-kinetics N-node network with burn-in."""
    n_nodes = W.shape[0]
    n_burn = int(round(burn_in / mc.dt))
    n_rec = int(round(T_sim / mc.dt))
    n_tot = n_burn + n_rec
    n_out = n_rec // ds_out
    out = np.empty((n_rep, n_nodes, n_out), dtype=np.float64)
    sq = np.sqrt(2.0 * D / mc.dt)

    c_EE = mc.c_EE
    c_IE = mc.c_IE
    c_EI = mc.c_EI
    c_II = mc.c_II
    thE = mc.theta_E
    thI = mc.theta_I
    sg = mc.sigma_sig
    dt = mc.dt

    for rep in prange(n_rep):
        np.random.seed(seed + rep)
        re = np.full(n_nodes, 0.5)
        ri = np.full(n_nodes, 0.5)
        xe = np.full(n_nodes, 0.5)
        ye = np.full(n_nodes, 0.5)
        xi = np.full(n_nodes, 0.5)
        yi = np.full(n_nodes, 0.5)
        ue = np.empty(n_nodes)
        ui = np.empty(n_nodes)
        coup = np.empty(n_nodes)
        sample = 0

        for step in range(n_tot):
            for i in range(n_nodes):
                wsum = 0.0
                for j in range(n_nodes):
                    if W[i, j] != 0.0:
                        wsum += W[i, j] * ye[j]
                if coupling_mode == 1:
                    ue[i] = c_EE * ye[i] - c_IE * yi[i] - thE + P_vec[i] + wsum
                    coup[i] = 0.0
                else:
                    ue_val = c_EE * ye[i] - c_IE * yi[i] - thE + P_vec[i]
                    ue[i] = ue_val
                    se_tmp = 1.0 / (1.0 + exp(-ue_val / sg))
                    coup[i] = se_tmp * (1.0 - se_tmp) / sg * wsum / tf
                ui[i] = c_EI * ye[i] - c_II * yi[i] - thI

            for i in range(n_nodes):
                se = 1.0 / (1.0 + exp(-ue[i] / sg))
                si = 1.0 / (1.0 + exp(-ui[i] / sg))
                re_new = re[i] + dt * ((-re[i] + se) / tf + coup[i] + sq * np.random.standard_normal())
                ri_new = ri[i] + dt * ((-ri[i] + si) / tf + sq * np.random.standard_normal())
                re[i] = min(1.0, max(0.0, re_new))
                ri[i] = min(1.0, max(0.0, ri_new))
                xe[i] += dt * (-xe[i] + re[i]) / trE_vec[i]
                ye[i] = min(1.0, max(0.0, ye[i] + dt * (-ye[i] + xe[i]) / tdE_vec[i]))
                xi[i] += dt * (-xi[i] + ri[i]) / trI_vec[i]
                yi[i] += dt * (-yi[i] + xi[i]) / tdI_vec[i]

            if step >= n_burn:
                rec_step = step - n_burn
                if (rec_step + 1) % ds_out == 0 and sample < n_out:
                    for i in range(n_nodes):
                        out[rep, i, sample] = ye[i]
                    sample += 1

    return out


def network_band_spectra(signals, fs_val, nperseg, noverlap, f_lo=1.5, f_hi=8.0):
    """Compute per-realisation (R, N, N) band-averaged coherence, ImCoh, |ImCoh|, and peak frequencies."""
    R, N, T = signals.shape
    step = nperseg - noverlap
    starts = np.arange(0, T - nperseg + 1, step)
    win = np.hanning(nperseg)
    scale = 1.0 / np.sum(win ** 2)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs_val)
    fmask = (freqs >= f_lo) & (freqs <= f_hi)
    nF = freqs.size

    coh_rep = np.empty((R, N, N), dtype=np.float64)
    sic_rep = np.empty((R, N, N), dtype=np.float64)
    aic_rep = np.empty((R, N, N), dtype=np.float64)
    psd_mean = np.zeros((R, N, nF), dtype=np.float64)

    Sxy_accum = np.zeros((N, N, fmask.sum()), dtype=np.complex128)
    psd_band_all = np.zeros((R, N, fmask.sum()), dtype=np.float64)

    for r in range(R):
        X = signals[r]
        nSeg = starts.size
        segs = np.empty((nSeg, N, nperseg), dtype=np.float64)
        for s_idx, st in enumerate(starts):
            seg = X[:, st:st + nperseg]
            seg = seg - seg.mean(axis=1, keepdims=True)
            segs[s_idx] = seg * win[None, :]
        F = np.fft.rfft(segs, axis=2)
        P_auto = np.mean(np.abs(F) ** 2, axis=0) * scale
        psd_mean[r] = P_auto
        F_b = F[:, :, fmask]
        Sxy = np.einsum("sif,sjf->ijf", F_b, np.conj(F_b)) * (scale / nSeg)
        Sxy_accum += Sxy
        P_b = P_auto[:, fmask]
        psd_band_all[r] = P_b
        den = np.maximum(np.sqrt(P_b[:, None, :] * P_b[None, :, :]), 1e-30)
        C_comp = Sxy / den
        coh_rep[r] = np.mean(np.abs(C_comp), axis=2)
        sic_rep[r] = np.mean(np.imag(C_comp), axis=2)
        aic_rep[r] = np.mean(np.abs(np.imag(C_comp)), axis=2)

    Sxy_pool = Sxy_accum / R
    P_b_pool = psd_band_all.mean(axis=0)
    den_pool = np.maximum(np.sqrt(P_b_pool[:, None, :] * P_b_pool[None, :, :]), 1e-30)
    C_pool = Sxy_pool / den_pool
    coh_pool = np.mean(np.abs(C_pool), axis=2)
    sic_pool = np.mean(np.imag(C_pool), axis=2)
    aic_pool = np.mean(np.abs(np.imag(C_pool)), axis=2)

    f_pk_mask = (freqs >= 0.5) & (freqs <= 15.0)
    f_sub = freqs[f_pk_mask]
    psd_avg = psd_mean.mean(axis=0)[:, f_pk_mask]
    f_peak = f_sub[np.argmax(psd_avg, axis=1)]

    return dict(
        freqs=freqs,
        fmask=fmask,
        coh_rep=coh_rep,
        sic_rep=sic_rep,
        aic_rep=aic_rep,
        coh_pool=coh_pool,
        sic_pool=sic_pool,
        aic_pool=aic_pool,
        f_peak=f_peak,
    )


def pairwise_deco_matrix(signals, lag):
    """Compute pairwise shifted-correlation irreversibility matrix (R, N, N)."""
    R, N, T = signals.shape
    bti_rep = np.empty((R, N, N), dtype=np.float64)
    asym_rep = np.empty((R, N, N), dtype=np.float64)
    for r in range(R):
        X = signals[r]
        X = X - X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True)
        sd[sd < 1e-12] = 1e-12
        X = X / sd
        fwd = X[:, :-lag] @ X[:, lag:].T / (T - lag)
        fwd = np.clip(fwd, -0.999999, 0.999999)
        FSf = -0.5 * np.log(1.0 - fwd ** 2)
        asym = FSf - FSf.T
        asym_rep[r] = asym
        bti_rep[r] = asym ** 2
    return bti_rep, asym_rep


def compute_node_morphology(signals):
    """Compute per-node mean rdsym and derivative skewness across realisations (R, N, T)."""
    R, N, _ = signals.shape
    rd = np.full((R, N), np.nan)
    dk = np.full((R, N), np.nan)
    for r in range(R):
        for i in range(N):
            wf = mc.wf_features_exact(signals[r, i], dt_step=mc.dt_s)
            rd[r, i] = wf["rdsym"]
            dk[r, i] = wf["dsk_exact"]
    return np.nanmean(rd, axis=0), np.nanmean(dk, axis=0), np.nanstd(rd, axis=0, ddof=1) / np.sqrt(R)


def anterior_posterior_masks(N):
    """Return boolean masks splitting bilateral anterior (32) and posterior (58) AAL90 nodes."""
    ant = (np.arange(N) < 16) | (np.arange(N) >= 74)
    return ant, ~ant


def run_condition(name, W, tdI_vec, margin=0.5, n_rep=20, T_sim=25.0, burn_in=10.0, D=0.0005, seed=5000, n_boot=200):
    print(f"[Connectome] Running {name} (N={W.shape[0]}, R={n_rep}, T={T_sim} s)...", flush=True)
    N = W.shape[0]
    ant_mask, post_mask = anterior_posterior_masks(N)
    trE_vec = np.full(N, mc.tau_r_E)
    tdE_vec = np.full(N, mc.tau_d_E)
    trI_vec = np.full(N, mc.tau_r_I)
    P_vec = np.empty(N)

    cache = {}
    for i in range(N):
        key = (float(tdE_vec[i]), float(tdI_vec[i]))
        if key not in cache:
            Ph, fh = mc.scan_bif(mc.sigma_sig, mc.theta_E, mc.theta_I, trE_vec[i], tdE_vec[i], trI_vec[i], tdI_vec[i], 6.0)
            cache[key] = (Ph, fh)
        P_vec[i] = cache[key][0] + margin

    sigs = sim_network_hetero_nb(
        W, trE_vec, tdE_vec, trI_vec, tdI_vec, P_vec,
        T_sim=T_sim, burn_in=burn_in, D=D, n_rep=n_rep, seed=seed,
    )

    spec = network_band_spectra(sigs, fs_val=mc.fs_s, nperseg=4000, noverlap=2000, f_lo=1.5, f_hi=8.0)
    bti_rep, asym_rep = pairwise_deco_matrix(sigs, lag=50)
    rdsym_mean, dsk_mean, rdsym_sem = compute_node_morphology(sigs)

    nperseg, noverlap = 4000, 2000
    R, _, T_len = sigs.shape
    step = nperseg - noverlap
    starts = np.arange(0, T_len - nperseg + 1, step)
    win = np.hanning(nperseg)
    scale = 1.0 / np.sum(win ** 2)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / mc.fs_s)
    fmask = (freqs >= 1.5) & (freqs <= 8.0)
    nSeg = starts.size
    nFb = int(fmask.sum())

    conn_upper = np.triu(W > 0, k=1)
    edge_i, edge_j = np.where(conn_upper)
    edge_is_aa = ant_mask[edge_i] & ant_mask[edge_j]
    edge_is_ap = (ant_mask[edge_i] & post_mask[edge_j]) | (post_mask[edge_i] & ant_mask[edge_j])
    edge_is_pp = post_mask[edge_i] & post_mask[edge_j]

    Sxy_edges = np.empty((R, edge_i.size, nFb), dtype=np.complex128)
    P_b_rep = np.empty((R, N, nFb), dtype=np.float64)
    for r in range(R):
        X = sigs[r]
        segs = np.empty((nSeg, N, nperseg), dtype=np.float64)
        for s_idx, st in enumerate(starts):
            seg = X[:, st:st + nperseg]
            segs[s_idx] = (seg - seg.mean(axis=1, keepdims=True)) * win[None, :]
        F_b = np.fft.rfft(segs, axis=2)[:, :, fmask]
        P_b_rep[r] = np.mean(np.abs(F_b) ** 2, axis=0) * scale
        Sxy_edges[r] = np.mean(F_b[:, edge_i, :] * np.conj(F_b[:, edge_j, :]), axis=0) * scale

    coh_pool_mean = float(spec["coh_pool"][conn_upper].mean())
    aic_pool_mean = float(spec["aic_pool"][conn_upper].mean())
    aa_mean = float(spec["aic_pool"][edge_i[edge_is_aa], edge_j[edge_is_aa]].mean())
    ap_mean = float(spec["aic_pool"][edge_i[edge_is_ap], edge_j[edge_is_ap]].mean())
    pp_mean = float(spec["aic_pool"][edge_i[edge_is_pp], edge_j[edge_is_pp]].mean())

    rng = np.random.default_rng(7000 + seed)
    boot_coh = np.empty(n_boot)
    boot_aic = np.empty(n_boot)
    boot_aa = np.empty(n_boot)
    boot_ap = np.empty(n_boot)
    boot_pp = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, R, size=R)
        S_b = Sxy_edges[idx].mean(axis=0)
        P_mean = P_b_rep[idx].mean(axis=0)
        den_b = np.maximum(np.sqrt(P_mean[edge_i] * P_mean[edge_j]), 1e-30)
        C_b = S_b / den_b
        coh_e = np.abs(C_b).mean(axis=1)
        aic_e = np.abs(np.imag(C_b)).mean(axis=1)
        boot_coh[b] = coh_e.mean()
        boot_aic[b] = aic_e.mean()
        boot_aa[b] = aic_e[edge_is_aa].mean()
        boot_ap[b] = aic_e[edge_is_ap].mean()
        boot_pp[b] = aic_e[edge_is_pp].mean()

    conn_both = (W > 0) & (~np.eye(N, dtype=bool))
    coh_conn_reps = np.array([spec["coh_rep"][r][conn_upper].mean() for r in range(n_rep)])
    aic_conn_reps = np.array([spec["aic_rep"][r][conn_upper].mean() for r in range(n_rep)])
    bti_conn_reps = np.array([bti_rep[r][conn_both].mean() for r in range(n_rep)])

    return dict(
        name=name,
        coh_pool=spec["coh_pool"],
        sic_pool=spec["sic_pool"],
        aic_pool=spec["aic_pool"],
        aic_rep=spec["aic_rep"],
        sic_rep=spec["sic_rep"],
        coh_rep=spec["coh_rep"],
        bti_mat=bti_rep.mean(axis=0),
        asym_mat=asym_rep.mean(axis=0),
        asym_rep=asym_rep,
        f_peak=spec["f_peak"],
        rdsym=rdsym_mean,
        rdsym_sem=rdsym_sem,
        dsk=dsk_mean,
        coh_conn_mean=float(coh_conn_reps.mean()),
        coh_conn_sem=float(coh_conn_reps.std(ddof=1) / np.sqrt(n_rep)),
        aic_conn_mean=float(aic_conn_reps.mean()),
        aic_conn_sem=float(aic_conn_reps.std(ddof=1) / np.sqrt(n_rep)),
        bti_conn_mean=float(bti_conn_reps.mean()),
        bti_conn_sem=float(bti_conn_reps.std(ddof=1) / np.sqrt(n_rep)),
        coh_pool_mean=coh_pool_mean,
        coh_pool_se=float(boot_coh.std(ddof=1)),
        aic_pool_mean=aic_pool_mean,
        aic_pool_se=float(boot_aic.std(ddof=1)),
        sub_aic=dict(
            aa_mean=aa_mean, aa_se=float(boot_aa.std(ddof=1)),
            ap_mean=ap_mean, ap_se=float(boot_ap.std(ddof=1)),
            pp_mean=pp_mean, pp_se=float(boot_pp.std(ddof=1)),
        ),
    )
