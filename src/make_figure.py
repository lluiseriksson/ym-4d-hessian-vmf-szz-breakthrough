import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh
from scipy.special import iv

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

# =====================================================================
# PANEL A: 4D Z^4 Threshold Landscape vs Shen-Zhu-Zhu (2023) & 4d BE Wall
# =====================================================================
labels = [
    r"$\mathrm{SU}(2)$ Axial Gap",
    r"$\mathrm{SU}(2)$ Unfix Gap",
    r"$\mathrm{SO}(3)$ Axial Gap",
    r"$\mathrm{SU}(2)$ Axial LSI",
    r"$\mathrm{SO}(3)$ Unfix Gap",
    r"$\mathrm{SU}(2)$ Unfix LSI",
    r"$\mathrm{SO}(100)$ Axial Gap",
    r"$\mathrm{Sp}(100)$ Axial Gap",
    r"$\mathrm{SU}(10^3)$ Axial Gap",
    r"$\mathrm{Sp}(4)$ Axial Gap",
    r"$\mathrm{SU}(10)$ Axial Gap",
    r"All $G$ Unfix LSI (Cor. 2.4)",
]
# Ratios relative to Shen-Zhu-Zhu (2023) baseline beta_SZZ(G, d=4)
ratios = [
    math.sqrt(3) / 28 * 48,   # 2.969x
    math.sqrt(3) / 36 * 48,   # 2.309x
    2.016,                    # SO(3) axial: 0.00700 / (1/288)
    0.0411 * 48,              # 1.973x
    1.737,                    # SO(3) unfix: 0.00603 / (1/288)
    0.0345 * 48,              # 1.656x
    1.584,                    # SO(100) axial
    1.568,                    # Sp(100) axial: 0.01650 / (101/9600)
    0.0316 * 48,              # 1.517x
    1.513,                    # Sp(4) axial: 0.01970 / (5/384)
    0.0313 * 48,              # 1.502x
    1.500,                    # Universal 4d BE LSI across ALL SU(N), SO(N), Sp(N)
]
colors = [
    "#0B5394", "#1C75BC", "#D35400", "#137A63",
    "#E67E22", "#2AA188", "#F39C12", "#B7950B",
    "#8E44AD", "#D4AC0D", "#9B59B6", "#6C3483",
]
y_pos = np.arange(len(labels))[::-1]
bars = ax1.barh(y_pos, ratios, color=colors, edgecolor="#222222", linewidth=0.5, height=0.68)

ax1.axvline(1.0, color="#444444", linestyle="--", linewidth=1.2, label=r"SZZ (2023) baseline ($1.000\times$)")
ax1.axvline(
    1.5,
    color="#6C3483",
    linestyle="-.",
    linewidth=1.3,
    label=r"Exact $4d$ BE wall ($1.500\times$, Thm. 2.3)",
)

for bar, r in zip(bars, ratios):
    ax1.text(
        r + 0.04,
        bar.get_y() + bar.get_height() / 2,
        f"{r:.3f}x" if r < 1.52 else f"{r:.2f}x",
        va="center",
        ha="left",
        fontsize=7.5,
        fontweight="bold",
    )

ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels)
ax1.set_xlabel(r"Certified threshold ratio $\beta / \beta_{\mathrm{SZZ}}(G, d=4)$")
ax1.set_title(r"(a) 4D $\mathbb{Z}^4$ Rigorous Thresholds vs. SZZ (2023) & $4d$ BE Wall")
ax1.set_xlim(0, 3.65)
ax1.set_ylim(-2.3, len(labels) - 0.3)
ax1.grid(axis="x", linestyle=":", alpha=0.4)
ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.5)

# =====================================================================
# PANEL B: Single-Link Von Mises-Fisher on SU(2) = S^3 (HS Metric)
# =====================================================================
N_pts = 70
xs, ws = leggauss(N_pts)
M_deg = 22
P = np.zeros((M_deg, N_pts))
dP = np.zeros((M_deg, N_pts))
P[0] = 1.0
P[1] = xs
dP[1] = 1.0
for m in range(2, M_deg):
    P[m] = ((2 * m - 1) * xs * P[m - 1] - (m - 1) * P[m - 2]) / m
    dP[m] = m * P[m - 1] + xs * dP[m - 1]

a_vals = np.linspace(0.0, 8.0, 41)
lam_exact = []
for a in a_vals:
    w_tot = ws * np.sqrt(1 - xs**2) * np.exp(a * (xs - 1.0))
    G1 = (P * (w_tot * (1 - xs**2))) @ P.T
    A1 = (dP * (w_tot * (1 - xs**2) ** 2)) @ dP.T
    B1 = (P * (w_tot * (-xs * (1 - xs**2)))) @ dP.T
    C1 = (P * (w_tot * (2.0 + xs**2))) @ P.T
    E1 = 0.5 * (A1 + B1 + B1.T + C1)
    evs1 = eigh(E1, G1, eigvals_only=True)
    lam_exact.append(evs1[0])
lam_exact = np.array(lam_exact)

barta_lo = 0.5 * np.maximum(3.0, np.minimum(0.09 * a_vals**2, 0.5 * a_vals))
be_lo = np.maximum(0.0, 1.0 - 0.5 * a_vals)
v2_vals = np.array([0.5 if a < 1e-12 else 2.0 * iv(2, a) / (a * iv(1, a)) for a in a_vals])

ax2.plot(a_vals, lam_exact, color="#0B5394", linewidth=2.0, label=r"Exact $\lambda_1(\mathrm{SU}(2), \nu_a)$ (HS)")
ax2.plot(
    a_vals,
    barta_lo,
    color="#137A63",
    linestyle="--",
    linewidth=1.8,
    label=r"Barta bound $\frac{1}{2}\max(3, \min(\frac{9}{100}a^2, \frac{a}{2}))$",
)
ax2.plot(
    a_vals,
    be_lo,
    color="#C0392B",
    linestyle=":",
    linewidth=1.8,
    label="Bakry–Émery " + r"$\max(0, 1 - a/2)$ (dies at $a=2$)",
)
ax2.axvline(2.0, color="#C0392B", linestyle=":", alpha=0.45, linewidth=1.0)

ax2_r = ax2.twinx()
ax2_r.plot(
    a_vals,
    v2_vals,
    color="#8E44AD",
    linestyle="-.",
    linewidth=1.6,
    label=r"Sharp sub-Gaussian $v^2(a) = \frac{2 I_2(a)}{a I_1(a)}$",
)
ax2_r.set_ylabel(r"Sharp sub-Gaussian proxy $v^2(a)$", color="#8E44AD")
ax2_r.tick_params(axis="y", labelcolor="#8E44AD")
ax2_r.set_ylim(0.0, 0.62)

ax2.set_xlabel("Von Mises–Fisher concentration " + r"$a = 2\|M\|_{\mathrm{op}}$")
ax2.set_ylabel(r"Single-link spectral gap (HS metric)")
ax2.set_title(r"(b) $\mathrm{SU}(2)\cong S^3$ Single-Link Gap & Sub-Gaussian Law")
ax2.set_xlim(0, 8.0)
ax2.set_ylim(-0.05, 4.6)
ax2.grid(True, linestyle=":", alpha=0.4)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_r.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

plt.tight_layout(w_pad=2.0)
out_pdf = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig_ym_szz_breakthrough.pdf")
plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
print("Saved vector figure:", out_pdf, flush=True)
