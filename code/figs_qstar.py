"""Figures of the paper (ideal MCT / ideal TMCT, gamma_alpha = 0, grid spacing dq sigma = 0.2).
Produces fig_cutoff, fig_fq, fig_beta, fig_fqt, fig_msd, fig_ds, fig_local_gamma, fig_tau.
usage: python3 figs_qstar.py   (environment: DATA = data directory [../data/],
                                FIGDIR = output directory [../figures])
Time-dependent results are read from DATA/curves/*.npz; the full files written by dynamics.py,
critN.py and vsdecay.py can be used there as well."""
import numpy as np
from matplotlib.lines import Line2D
from figstyle import *
from lam import exponents

import os, re
D = os.environ.get("DATA", "../data/").rstrip("/") + "/"
DC = D + "curves/"
QS = 28
Q2 = "25.4"          # example of a cutoff below q*


def lamdq():
    """parse DATA/lam_dq.dat -> {(theory, qc): (phi_c, lambda)}"""
    out = {}
    for l in open(D + "lam_dq.dat"):
        m = re.match(r"(\w+) dq=0.2 qc=\s*([\d.]+) phi_c=([\d.]+) lambda=([\d.]+)", l)
        if m:
            out[(m.group(1), round(float(m.group(2)), 1))] = (float(m.group(3)), float(m.group(4)))
    return out


LD = lamdq()
LAM = {(th, q): LD[(th, float(q))][1] for th in ["MCT", "TMCT"] for q in ["28", Q2]}
COL = {"MCT": C_MCT, "TMCT": C_TMCT}
NM = {"MCT": "ideal MCT", "TMCT": "ideal TMCT"}
PHIS = [0.40, 0.50, 0.55, 0.58]
CG = os.environ.get("CG", "#8B1A1A")   # colour of the glass-state ideal TMCT curve (phi = 0.59)


def gam(lam):
    a, b = exponents(lam)
    return 1 / (2 * a) + 1 / (2 * b)


def load(fn):
    r = np.load(fn)
    o = np.argsort(r["t"]); o = o[r["t"][o] > 0]
    n = r["t"].shape[0]
    return {k: (r[k][o] if r[k].ndim and r[k].shape[0] == n else r[k]) for k in r.files}


def pick(base):
    base = DC + base
    return base + "_N1024.npz" if os.path.exists(base + "_N1024.npz") else base + ".npz"


def iq(qv, q):
    return int(np.argmin(np.abs(q - qv)))


# ---------------------------------------------------------------- fig_cutoff
def cut_data(th):
    rows = {k[1]: v for k, v in LD.items() if k[0] == th}
    q = np.array(sorted(k for k in rows if 14 <= k <= 50))
    return q, np.array([rows[k][0] for k in q]), np.array([rows[k][1] for k in q])


fig, axs = plt.subplots(3, 1, figsize=(W1, 5.4), sharex=True)
PINF = {th: LD[(th, max(k[1] for k in LD if k[0] == th))][0] for th in ["MCT", "TMCT"]}
for th, mk in [("TMCT", "o"), ("MCT", "s")]:
    q, pc, la = cut_data(th)
    dp = np.clip(pc - PINF[th], 1e-7, None)
    axs[0].semilogy(q, dp, mk + "-", color=COL[th], ms=3, label=NM[th])
    axs[1].plot(q, la, mk + "-", color=COL[th], ms=3)
    axs[2].plot(q, [gam(l) for l in la], mk + "-", color=COL[th], ms=3)
for ax in axs:
    ax.axvline(QS, color="0.7", lw=0.7, ls=":")
axs[0].set_ylim(5e-8, 0.2); axs[0].set_ylabel(r"$\varphi_c(q_c)-\varphi_c(\infty)$")
axs[0].legend(loc="upper right")
axs[1].set_ylabel(r"$\lambda$"); axs[1].set_ylim(0.64, 0.88)
axs[2].set_ylabel(r"$\gamma=1/2a+1/2b$"); axs[2].axhline(2.0, color="0.5", lw=0.7, ls="--")
axs[2].set_xlabel(r"$q_c\sigma$"); axs[2].set_xlim(15, 50)
for ax, s_, y_ in zip(axs, "abc", [0.06, 0.86, 0.86]):
    ax.text(0.03, y_, f"({s_})", transform=ax.transAxes)
axs[0].text(QS + 0.4, 2e-2, r"$q^*$", fontsize=8, color="0.4")
fig.tight_layout(h_pad=0.3); save(fig, "fig_cutoff")

# ---------------------------------------------------------------- fig_fq
fig, axs = plt.subplots(2, 1, figsize=(W1, 4.6), sharex=True,
                        gridspec_kw={"height_ratios": [1.25, 1]})
ax = axs[0]
for th in ["MCT", "TMCT"]:
    d = np.loadtxt(D + f"fc_{th}_qc{QS}.dat"); d = d[d[:, 0] > 0.5]
    ax.plot(d[:, 0], d[:, 1], color=COL[th], label=rf"{NM[th]}, $q_c\sigma={QS}$")
d = np.loadtxt(D + "fc_TMCT_qc40.dat"); d = d[d[:, 0] > 0.5][::2]
ax.plot(d[:, 0], d[:, 1], "o", ms=2.5, mfc="none", color=COL["TMCT"], mew=0.6, label=r"ideal TMCT, $q_c\sigma=40$")
ax.set_ylim(0, 1); ax.set_ylabel(r"$f_q^{\infty,c}$")
ax.legend(loc="upper right")
ax.text(0.03, 0.88, "(a)", transform=ax.transAxes)
ax = axs[1]
for th, mk in [("MCT", "s"), ("TMCT", "o")]:
    dd = np.loadtxt(D + f"fc_{th}_qc40.dat"); dd = dd[(dd[:, 0] > 0.5) & (dd[:, 1] > 1e-40)]
    ax.semilogy(dd[:, 0], dd[:, 1], color=COL[th], label=rf"{NM[th]}, $q_c\sigma=40$")
ax.set_ylim(1e-30, 3); ax.set_yticks([1e-30, 1e-20, 1e-10, 1])
ax.axvline(QS, color="0.6", lw=0.7, ls=":")
ax.text(QS + 0.5, 1e-27, r"$q^*$", fontsize=8, color="0.4")
ax.set_ylabel(r"$f_q^{\infty,c}$"); ax.set_xlabel(r"$q\sigma$"); ax.set_xlim(0, 40)
ax.legend(loc="lower left")
ax.text(0.03, 0.88, "(b)", transform=ax.transAxes)
fig.tight_layout(h_pad=0.3); save(fig, "fig_fq")

# ---------------------------------------------------------------- fig_beta
QB = 10.6
fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.7))
for th in ["MCT", "TMCT"]:
    a, b = exponents(LAM[(th, "28")])
    fcd = np.loadtxt(D + f"fc_{th}_qc{QS}.dat"); IQ = iq(QB, fcd[:, 0]); fc = fcd[IQ, 1]
    r = load(pick(f"crit_{th}_qc{QS}")); t = r["t"]; d = r["fc"][:, iq(fcd[IQ, 0], r["q"])] - fc
    s = d > 0
    axs[0].plot(np.log10(t[s]), np.log10(d[s]), color=COL[th], label=NM[th])
    d1 = np.interp(2.5, np.log10(t[s]), d[s])
    x = np.linspace(0, 9, 10)
    axs[0].plot(x, np.log10(d1) - a * (x - 2.5), color=COL[th], ls="--", lw=0.8)
    if th == "TMCT":
        axs[0].text(6.0, np.log10(d1) - a * 3.5 + 0.2, rf"$a={a:.3f}$", color=COL[th], fontsize=7.5)
    else:
        axs[0].text(4.6, -3.38, rf"$a={a:.3f}$", color=COL[th], fontsize=7.5)
    r = load(pick(f"vs_{th}_qc{QS}_eps1e-05")); t = r["t"]; d = fc - r["fc"][:, iq(fcd[IQ, 0], r["q"])]
    s = (d > 1e-4) & (t > 10)
    axs[1].plot(np.log10(t[s]), np.log10(d[s] / fc), color=COL[th], label=NM[th])
    ref = (d / fc > 0.01) & (d / fc < 0.03) & (t > 10)
    tr = np.exp(np.mean(np.log(t[ref]))); dr = np.exp(np.mean(np.log(d[ref] / fc)))
    x = np.linspace(np.log10(tr) - 3, np.log10(tr) + 1.2, 10)
    axs[1].plot(x, np.log10(dr) + b * (x - np.log10(tr)), color=COL[th], ls="--", lw=0.8)
    if th == "TMCT":
        axs[1].text(np.log10(tr) + 0.4, np.log10(dr) - 0.35, rf"$b={b:.3f}$", color=COL[th], fontsize=7.5)
    else:
        axs[1].text(np.log10(tr) - 0.4, np.log10(dr) + 0.25, rf"$b={b:.3f}$", color=COL[th], fontsize=7.5, ha="right")
axs[0].set_xlim(0, 9); axs[0].set_ylim(-3.5, -0.5)
axs[0].set_xlabel(r"$\log_{10}(t/t_0)$"); axs[0].set_ylabel(r"$\log_{10}[f_c(q,t)-f_q^{\infty,c}]$")
axs[0].text(0.03, 0.04, r"(a) $\varphi=\varphi_c$", transform=axs[0].transAxes)
axs[0].legend(loc="upper right")
axs[1].set_ylim(-3.5, 0.2); axs[1].set_xlim(3, 16)
axs[1].set_xlabel(r"$\log_{10}(t/t_0)$"); axs[1].set_ylabel(r"$\log_{10}[1-f_c(q,t)/f_q^{\infty,c}]$")
axs[1].text(0.03, 0.92, r"(b) $1-\varphi/\varphi_c=10^{-5}$", transform=axs[1].transAxes)
axs[1].legend(loc="lower right")
fig.tight_layout(); save(fig, "fig_beta")

# ---------------------------------------------------------------- fig_fqt
IQ7 = None
fig, axs = plt.subplots(2, 1, figsize=(W1, 4.8), sharex=True)
for ax, key, lab in [(axs[0], "fc", r"$f_c(q,t)$"), (axs[1], "fs", r"$f_s(q,t)$")]:
    for th in ["TMCT", "MCT"]:
        for phi in PHIS:
            r = load(DC + f"res_{th}_phi{phi:.4f}_qc{QS}.npz"); IQ7 = iq(7.4, r["q"])
            ax.plot(np.log10(r["t"]), r[key][:, IQ7], color=COL[th], ls="-" if th == "TMCT" else "--")
    rg = load(DC + f"res_TMCT_phi0.5900_qc{QS}.npz")
    ax.plot(np.log10(rg["t"]), rg[key][:, IQ7], color=CG, ls="-.", lw=1.2)
    ax.set_ylim(0, 1.02); ax.set_ylabel(lab)
axs[1].set_xlim(-2.5, 9); axs[1].set_xlabel(r"$\log_{10}(t/t_0)$")
h = [Line2D([], [], color=C_TMCT, label="ideal TMCT"), Line2D([], [], color=C_MCT, ls="--", label="ideal MCT")]
hg = h + [Line2D([], [], color=CG, ls="-.", lw=1.2, label=r"ideal TMCT, $\varphi=0.59$")]
axs[0].legend(handles=hg, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, borderaxespad=0.2,
              fontsize=7, handlelength=1.8, columnspacing=1.0)
axs[0].text(8.8, 0.12, rf"(a) $q\sigma={r['q'][IQ7]:.1f}$", ha="right")
axs[1].text(0.03, 0.06, "(b)", transform=axs[1].transAxes)
pass
fig.tight_layout(h_pad=0.3); save(fig, "fig_fqt")

# ---------------------------------------------------------------- fig_msd
fig, ax = plt.subplots(figsize=(W1, 2.9))
for th in ["TMCT", "MCT"]:
    for phi in PHIS:
        r = load(DC + f"res_{th}_phi{phi:.4f}_qc{QS}.npz")
        ax.plot(np.log10(r["t"]), np.log10(r["M2"]), color=COL[th], ls="-" if th == "TMCT" else "--")
rg = load(DC + f"res_TMCT_phi0.5900_qc{QS}.npz")
ax.plot(np.log10(rg["t"]), np.log10(rg["M2"]), color=CG, ls="-.", lw=1.2)
x = np.linspace(-2, 0, 5); ax.plot(x, np.log10(3) + 2 * x, color="0.5", lw=0.7, ls=":")
ax.set_xlim(-2, 9); ax.set_ylim(-4, 5)
ax.set_xlabel(r"$\log_{10}(t/t_0)$"); ax.set_ylabel(r"$\log_{10}(M_2(t)/\sigma^2)$")
ax.legend(handles=hg, loc="upper left", fontsize=7)
ax.text(0.97, 0.03, r"$\varphi=0.40,\,0.50,\,0.55,\,0.58$" + "\n(top to bottom)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
save(fig, "fig_msd")

# ---------------------------------------------------------------- fig_ds
md = np.loadtxt(D + "md2003_sigma_vth.dat")
fig, ax = plt.subplots(figsize=(W1, 2.9))
for th in ["TMCT", "MCT"]:
    for qc, ls in [("28", "-"), (Q2, "--")]:
        pts = []
        try:
            pts += [(p, D) for p, D, _ in np.loadtxt(D + f"ds_low_{th}_qc{qc}.dat", ndmin=2)]
        except OSError:
            pass
        sc = np.loadtxt(D + f"ds_scan_{th}_qc{qc}.dat")
        pts += [(p, D) for p, D in sc[:, [1, 2]]]
        pts = np.array(sorted(pts))
        ax.semilogy(pts[:, 0], pts[:, 1], ls=ls, color=COL[th],
                    label=rf"{NM[th]}, $q_c\sigma={qc}$")
for pol, mk in [(0.0, "^"), (0.06, "v")]:
    m = md[md[:, 2] == pol]
    ax.semilogy(m[:, 0], m[:, 1], mk, color="k", mfc="white", ms=4,
                label=f"MD {int(pol*100)}%" if pol else "MD mono")
ax.set_xlim(0, 0.6); ax.set_ylim(1e-6, 10)
ax.set_xlabel(r"$\varphi$"); ax.set_ylabel(r"$D_s/(\sigma v_{th})$")
ax.legend(loc="lower left", fontsize=7)
save(fig, "fig_ds")

# ---------------------------------------------------------------- fig_local_gamma
def local(eps, D):
    s = np.diff(np.log(D)) / np.diff(np.log(eps)); return np.sqrt(eps[1:] * eps[:-1]), s


fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.9), sharey=True)
m6 = md[md[:, 2] == 0.06]
em, sm = local(1 - m6[:, 0] / 0.5845, m6[:, 1])
for ax, th in [(axs[0], "TMCT"), (axs[1], "MCT")]:
    ax.axvspan(0.04, 0.15, color="0.9", zorder=0)
    for qc, ls, mk in [(Q2, "--", "o"), ("28", "-", "s")]:
        d = np.loadtxt(D + f"ds_scan_{th}_qc{qc}.dat"); e, s = local(d[:, 0], d[:, 2])
        g = gam(LAM[(th, qc)])
        ax.semilogx(e, s, ls=ls, marker=mk, ms=3.5, color=COL[th],
                    label=rf"$q_c\sigma={qc}$ ($\gamma={g:.2f}$)")
        ax.axhline(g, color=COL[th], lw=0.7, ls=ls, alpha=0.6)
    ax.semilogx(em, sm, "v", color="k", mfc="white", ms=5, label="MD 6%")
    ax.set_xlim(1.5e-3, 0.5); ax.set_xlabel(r"$\epsilon=1-\varphi/\varphi_c$")
    ax.text(0.03, 0.92, f"({'a' if th == 'TMCT' else 'b'}) {NM[th]}", transform=ax.transAxes)
    ax.legend(loc="lower left", fontsize=7)
axs[0].set_ylabel(r"$d\ln D_s/d\ln\epsilon$"); axs[0].set_ylim(1.0, 3.8)
fig.tight_layout(); save(fig, "fig_local_gamma")
# ---------------------------------------------------------------- fig_tau
fig, axs = plt.subplots(1, 2, figsize=(2 * W1, 2.9), sharey=True)
for ax, th in [(axs[0], "TMCT"), (axs[1], "MCT")]:
    ax.axvspan(0.04, 0.15, color="0.9", zorder=0)
    d = np.loadtxt(D + f"tau_scan_{th}_qc{QS}.dat")
    e, sc = local(d[:, 0], d[:, 2]); _, ss = local(d[:, 0], d[:, 3]); _, sd = local(d[:, 0], d[:, 6])
    k = e < 0.3; e, sc, ss, sd = e[k], sc[k], ss[k], sd[k]
    ax.semilogx(e, -sc, ls="-", marker="s", ms=3.5, color=COL[th], label=r"$\tau_c$ ($q\sigma=7.3$)")
    ax.semilogx(e, -ss, ls="--", marker="o", ms=3.5, mfc="white", color=COL[th], label=r"$\tau_s$ ($q\sigma=7.3$)")
    ax.semilogx(e, sd, ls=":", color="k", lw=1.0, label=r"$D_s$")
    g = gam(LAM[(th, str(QS))]); ax.axhline(g, color=COL[th], lw=0.7, alpha=0.6)
    ax.text(0.97, g + 0.04, rf"$\gamma={g:.2f}$", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7)
    ax.set_xlim(1.5e-3, 0.3); ax.set_xlabel(r"$\epsilon=1-\varphi/\varphi_c$")
    ax.text(0.03, 0.92, f"({'a' if th == 'TMCT' else 'b'}) {NM[th]}", transform=ax.transAxes)
    ax.legend(loc="lower left", fontsize=7)
axs[0].set_ylabel(r"$-d\ln\tau_\alpha/d\ln\epsilon$, $d\ln D_s/d\ln\epsilon$"); axs[0].set_ylim(1.0, 3.8)
fig.tight_layout(); save(fig, "fig_tau")
print("done")
