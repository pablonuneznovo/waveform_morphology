"""Multivariate autoregressive (MVAR) estimation and gPDC helpers."""

import numpy as np


def fit_var(X, p):
    n, T = X.shape
    Z = np.vstack([X[:, p - k:T - k] for k in range(1, p + 1)])
    Y = X[:, p:]
    B, *_ = np.linalg.lstsq(Z.T, Y.T, rcond=None)
    B = B.T
    resid = Y - B @ Z
    Sigma = np.cov(resid)
    return [B[:, (k - 1) * n:k * n] for k in range(1, p + 1)], Sigma


def var_pdc(Aks, Sigma, f_vec, dt_s, i_src, i_tgt):
    n = Aks[0].shape[0]
    sig2 = np.diag(Sigma).real
    out = np.empty(f_vec.size)
    for k, f in enumerate(f_vec):
        Af = np.eye(n, dtype=complex)
        for lag, Ak in enumerate(Aks, start=1):
            Af -= Ak * np.exp(-1j * 2 * np.pi * f * lag * dt_s)
        col = np.abs(Af[:, i_src]) ** 2 / sig2
        out[k] = (np.abs(Af[i_tgt, i_src]) ** 2 / sig2[i_tgt]) / col.sum()
    return out


def band_pdc(Aks, Sigma, dt_s, band, i_src, i_tgt, nfreq=40):
    fb = np.linspace(band[0], band[1], nfreq)
    return var_pdc(Aks, Sigma, fb, dt_s, i_src, i_tgt).mean()
