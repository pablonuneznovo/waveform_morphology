"""Figure 3: Phase-dependent perturbation responses and interaction shifts."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(REPO_DIR, "lib")
ABSTRACTS_DIR = os.path.join(REPO_DIR, "abstracts")
FIG_OUT = os.path.join(REPO_DIR, "figures")
CACHE_DIR = os.path.join(REPO_DIR, "cache")
os.makedirs(FIG_OUT, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

import perturbation_sim as ps  # noqa: E402


def compute_or_load():
    cache_path = os.path.join(CACHE_DIR, "fig3_data.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    kappa = 0.5
    b_list = []
    for tdE in (0.015, 0.04):
        Pn, fhn = ps.working_point(tdE)
        states, period, _ = ps.cycle_states(tdE, Pn, fhn)
        Z = ps.prc(states, period, tdE, Pn)
        ph = np.linspace(0, 1, states.shape[1], endpoint=False)
        b_list.append((ph, Z))

    tdE = 0.015
    Ph, fh = ps.hopf_point(tdE)
    P = Ph + 0.8
    td_slow = 0.040
    Ph_slow, fh_slow = ps.hopf_point(td_slow)
    P_slow = Ph_slow + 0.8
    nph = 40
    c_ph = np.linspace(0, 1, nph, endpoint=False)
    b_info = {}
    c_curves = []
    c_pba_fast = None
    for td_cur, P_cur, fh_cur, W, tl, show_ba in [
        (tdE, P, fh, np.array([[0.0, 0.0], [kappa, 0.0]]), "Fast Dir (15 ms)", True),
        (tdE, P, fh, np.array([[0.0, kappa / 2], [kappa / 2, 0.0]]), "Fast Sym (15 ms)", False),
        (td_slow, P_slow, fh_slow, np.array([[0.0, 0.0], [kappa, 0.0]]), "Slow Dir (40 ms)", False),
        (td_slow, P_slow, fh_slow, np.array([[0.0, kappa / 2], [kappa / 2, 0.0]]), "Slow Sym (40 ms)", False),
    ]:
        Stc, period, yAc, _ = ps.pair_cycle(td_cur, P_cur, W, fh_cur)
        b_info[tl] = (period, float(yAc.mean()), td_cur, P_cur, 1.0 / (period * ps.dt))
        L = 2 * period
        idx = np.round(np.linspace(0, period, nph, endpoint=False)).astype(int)
        Pab = np.empty(nph)
        Pba = np.empty(nph)
        for k, ii in enumerate(idx):
            s0 = list(Stc[:, ii])
            bA, bB = ps.integrate_pair(s0, L, td_cur, P_cur, W)
            _, kAB = ps.integrate_pair(s0, L, td_cur, P_cur, W, kick_node="A")
            Pab[k] = np.sqrt(np.mean((kAB - bB)[:period] ** 2))
            if show_ba:
                kBA, _ = ps.integrate_pair(s0, L, td_cur, P_cur, W, kick_node="B")
                Pba[k] = np.sqrt(np.mean((kBA - bA)[:period] ** 2))
        c_curves.append((tl, Pab))
        if show_ba:
            c_pba_fast = Pba

    D = 0.0008
    T = 80.0
    burn_in = 10.0
    eps_train = 0.12
    nRepC = 30
    phis = np.linspace(0, 1, 8, endpoint=False)
    fs_s = 1.0 / ps.dt_s
    nseg = int(round(4.0 * fs_s))
    conds = [
        ("Fast Dir (15 ms)", (0.0, kappa), 4100),
        ("Fast Sym (15 ms)", (kappa / 2, kappa / 2), 4200),
        ("Slow Sym (40 ms)", (kappa / 2, kappa / 2), 4300),
    ]
    res_de = {}
    for tl, (w01, w10), seed_c in conds:
        per_c, thr_c, td_cur, P_cur, f_act = b_info[tl]
        phiv = np.array([np.nan, -1.0] + list(phis))
        w01v = np.full(phiv.size, w01)
        w10v = np.full(phiv.size, w10)
        thrs = np.full(phiv.size, thr_c)
        pers = np.full(phiv.size, per_c, dtype=np.int64)
        print(f"Running Fig 3d-e: {tl} (f={f_act:.2f} Hz)...", flush=True)
        outA, outB = ps.run_pair_perturbed_nb(nRepC, w01v, w10v, phiv, td_cur, P_cur, D, T, burn_in, thrs, pers, eps_train, seed_c)
        deco_lag = max(1, int(round(0.05 / ps.dt_s)))
        band = (max(0.5, f_act - 2.0), f_act + 2.0)
        irr = np.empty(phiv.size)
        irr_sem = np.empty(phiv.size)
        ico = np.empty(phiv.size)
        ico_sem = np.empty(phiv.size)
        for j in range(phiv.size):
            bvals = [ps.reversibility_deco(np.vstack([outA[m, j], outB[m, j]]), deco_lag) for m in range(nRepC)]
            irr[j] = np.mean(bvals)
            irr_sem[j] = np.std(bvals, ddof=1) / np.sqrt(nRepC)
            ico[j], ico_sem[j] = ps.pooled_icoh_and_se(outA[:, j], outB[:, j], fs_s, nseg, band, nboot=200, seed=100 + j + seed_c)
        res_de[tl] = dict(irr=irr, irr_sem=irr_sem, ico=ico, ico_sem=ico_sem)

    de_labels = np.array(list(res_de.keys()))
    de_irr = np.stack([res_de[k]["irr"] for k in res_de])
    de_irr_sem = np.stack([res_de[k]["irr_sem"] for k in res_de])
    de_ico = np.stack([res_de[k]["ico"] for k in res_de])
    de_ico_sem = np.stack([res_de[k]["ico_sem"] for k in res_de])
    data = dict(
        b_ph_0=b_list[0][0], b_Z_0=b_list[0][1],
        b_ph_1=b_list[1][0], b_Z_1=b_list[1][1],
        c_ph=c_ph,
        c_labels=np.array([t for t, _ in c_curves]),
        c_pab=np.stack([p for _, p in c_curves]),
        c_pba_fast=c_pba_fast,
        phis=phis,
        de_labels=de_labels, de_irr=de_irr, de_irr_sem=de_irr_sem,
        de_ico=de_ico, de_ico_sem=de_ico_sem,
    )
    np.savez_compressed(cache_path, **data)
    return data


def compute_and_plot():
    data = compute_or_load()
    ps.set_style()
    img = plt.imread(os.path.join(ABSTRACTS_DIR, "Figure 4.png"))
    aspect = img.shape[1] / img.shape[0]
    scale = 0.72
    usable_w = ps.FIG_WIDTH["double"] * 0.91
    schem_h = scale * usable_w / aspect
    data_h = 3.50
    total_h = schem_h + data_h + 0.24

    fig = ps.figure(width="double", height=total_h)
    top_margin = 0.04
    bottom_margin = 0.42
    gap = 0.22
    schem_top = 1.0 - top_margin / total_h
    schem_bottom = schem_top - schem_h / total_h
    data_top = schem_bottom - gap / total_h
    data_bottom = bottom_margin / total_h
    inset = 0.91 * (1.0 - scale) / 2.0

    gs_top = fig.add_gridspec(1, 1, left=0.07 + inset, right=0.985 - inset, top=schem_top, bottom=schem_bottom)
    gs_bot = fig.add_gridspec(2, 2, left=0.075, right=0.985, top=data_top, bottom=data_bottom, hspace=0.38, wspace=0.28)

    ax = fig.add_subplot(gs_top[0, 0])
    ax.imshow(img, aspect="equal")
    ax.axis("off")
    ps.panel_label(ax, "a", x=-0.02, y=1.03)

    ax = fig.add_subplot(gs_bot[0, 0])
    z_min, z_max = np.inf, -np.inf
    for (ph, Z), (c, lab) in zip(
        [(data["b_ph_0"], data["b_Z_0"]), (data["b_ph_1"], data["b_Z_1"])],
        [(ps.C_DIR, "fast $\\tau_d$ (skewed)"), (ps.C_SYM, "slow $\\tau_d$ (sinusoidal)")],
    ):
        ax.plot(ph, Z, "o-", color=c, ms=2.8, label=lab)
        z_min = min(z_min, float(np.nanmin(Z)))
        z_max = max(z_max, float(np.nanmax(Z)))
    ax.axhline(0, ls=":", lw=0.5, color=ps.C_BASE)
    ax.set_ylim(z_min - 0.25, z_max * 1.25)
    ax.set_xlabel("Absolute phase of perturbation")
    ax.set_ylabel("Phase response $Z(\\phi)$")
    ax.legend(fontsize=5.2, loc="upper right")
    ps.despine(ax)
    ps.panel_label(ax, "b", x=-0.16, y=1.13)

    ax = fig.add_subplot(gs_bot[0, 1])
    c_styles = [
        (ps.C_DIR, "o", "-", True),
        (ps.C_SYM, "s", "-", False),
        (ps.C_MORPH, "^", "--", False),
        (ps.NPG_COLORS["green"], "d", "--", False),
    ]
    rms_max = 0.0
    c_ph = data["c_ph"]
    for tl, Pab, (c, mk, ls, show_ba) in zip(data["c_labels"], data["c_pab"], c_styles):
        rms_max = max(rms_max, float(Pab.max()))
        ax.plot(c_ph, Pab, mk + ls, color=c, ms=2.4, label=f"{str(tl)} A$\\to$B")
        if show_ba:
            ax.plot(c_ph, data["c_pba_fast"], mk + ":", color=c, ms=2.4, alpha=0.55, label="Fast Dir B$\\to$A")
    ax.set_ylim(-0.0005, rms_max * 1.32)
    ax.set_xlabel("Absolute phase of perturbation")
    ax.set_ylabel("Propagated response (rms)")
    ax.legend(fontsize=4.5, loc="upper left", ncol=2, columnspacing=0.6)
    ps.despine(ax)
    ps.panel_label(ax, "c", x=-0.16, y=1.13)

    phis = data["phis"]
    cond_styles = [
        ("Fast Dir (15 ms)", ps.C_DIR, "o", "-"),
        ("Fast Sym (15 ms)", ps.C_SYM, "s", "-"),
        ("Slow Sym (40 ms)", ps.C_MORPH, "^", "--"),
    ]
    ax_d = fig.add_subplot(gs_bot[1, 0])
    ax_e = fig.add_subplot(gs_bot[1, 1])
    max_d, max_e = 0.0, 0.0
    for idx_c, (tl, col, mk, ls) in enumerate(cond_styles):
        for ax, vals, sems, mx_ref in [
            (ax_d, data["de_irr"][idx_c], data["de_irr_sem"][idx_c], "d"),
            (ax_e, data["de_ico"][idx_c], data["de_ico_sem"][idx_c], "e"),
        ]:
            base = vals[0]
            randv = vals[1]
            vv, se = vals[2:], sems[2:]
            ax.plot(phis, vv, mk + ls, color=col, ms=2.8, label=tl)
            ax.fill_between(phis, vv - se, vv + se, color=col, alpha=0.15, lw=0)
            ax.axhline(base, ls="--", lw=0.6, color=col, alpha=0.55)
            ax.axhline(randv, ls=":", lw=0.9, color=col, alpha=0.8)
            cur_mx = float(max((vv + se).max(), base, randv))
            if mx_ref == "d":
                max_d = max(max_d, cur_mx)
            else:
                max_e = max(max_e, cur_mx)

    ax_d.set_ylim(-0.04, max_d * 1.32)
    ax_d.set_xlabel("Phase of perturbation $\\phi$")
    ax_d.set_ylabel("Bivariate irreversibility")
    ps.despine(ax_d)
    ps.panel_label(ax_d, "d", x=-0.16, y=1.13)

    ax_e.set_ylim(-0.02, max_e * 1.35)
    ax_e.set_xlabel("Phase of perturbation $\\phi$")
    ax_e.set_ylabel("$|$Imaginary coherency$|$")
    ps.despine(ax_e)
    ps.panel_label(ax_e, "e", x=-0.16, y=1.13)

    handles = [
        Line2D([], [], color=ps.C_DIR, marker="o", ls="-", ms=2.8, label="Fast Dir (15 ms)"),
        Line2D([], [], color=ps.C_SYM, marker="s", ls="-", ms=2.8, label="Fast Sym (15 ms)"),
        Line2D([], [], color=ps.C_MORPH, marker="^", ls="--", ms=2.8, label="Slow Sym (40 ms)"),
        Line2D([], [], color=ps.C_BASE, ls="--", label="unperturbed"),
        Line2D([], [], color=ps.C_BASE, ls=":", label="random phase"),
    ]
    ax_d.legend(handles=handles, fontsize=4.5, loc="upper left", ncol=2, columnspacing=0.6)
    ax_e.legend(handles=handles[:3], fontsize=4.5, loc="upper left", ncol=1)
    ps.save_figure(fig, os.path.join(FIG_OUT, "fig3"), formats=("png", "svg"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    compute_and_plot()
