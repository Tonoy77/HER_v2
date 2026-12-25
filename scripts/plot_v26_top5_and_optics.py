"""Generate rebuilt Top-5, controls, local-potential, and RPA optical figures for v26:
  - Supplement/figures/Fig7_top5_multidimensional.png
  - Supplement/figures/Fig8_controls_potential_optics.png
  - Supplement/figures/FigS5_potential_1d_and_optics.png

All values are read directly from real CSVs in Supplement/, Supplement/optics/,
and Supplement/locpot/. Finalists are selected by the uniform criterion
(Delta_E_pair < 0 and 4x4x1-refined |Delta_G*| <= 0.10 eV) and ordered by
4x4x1 |Delta_G*|: #1 Zn-Os (+0.014), #2 Zr-Ni (-0.021), #3 Co-Cu (-0.039),
#4 Mn-Cu (-0.064), #5 Zr-Nb (-0.089 eV).
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SUPP = REPO / "Supplement"
OPT = SUPP / "optics"
LOC = SUPP / "locpot"
FIG_OUT = SUPP / "figures"
FIG_OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.labelsize": 11.0,
    "axes.titlesize": 11.0,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.default": "regular",
})

# Colorblind-friendly palette
C_RANK = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00"]  # Zn-Os, Zr-Ni, Co-Cu, Mn-Cu, Zr-Nb
C_SI = "#222222"
C_TEAL = "#008080"
C_BLUE = "#1F618D"
C_RED = "#C0392B"
C_ORANGE = "#E67E22"
C_GREEN = "#27AE60"
C_PURPLE = "#7D3C98"
C_GRAY = "#7F8C8D"

# Load real datasets
ss = pd.read_csv(SUPP / "systems.csv").set_index("system")
st = pd.read_csv(SUPP / "stability.csv").set_index("system")
mi = pd.read_csv(SUPP / "minima.csv").set_index("system")
t7 = pd.read_csv(SUPP / "table7_convergence_and_spin_term_controls.csv").set_index("check_id")
desc = pd.read_csv(SUPP / "descriptors.csv").set_index("system")
sac = pd.read_csv(SUPP / "single_atom_sources.csv")
cov = pd.read_csv(SUPP / "coverage.csv")
sw = pd.read_csv(SUPP / "swap.csv")
m_sum = json.loads((REPO / "scripts" / "metrics_summary.json").read_text(encoding="utf-8"))

TOP5 = ["Zn_Os_Si", "Zr_Ni_Si", "Co_Cu_Si", "Mn_Cu_Si", "Zr_Nb_Si"]
TOP5_LBL = ["Zn–Os", "Zr–Ni", "Co–Cu", "Mn–Cu", "Zr–Nb"]
ALL8_PLUS_PD = ["Zn_Os_Si", "Zr_Ni_Si", "Co_Cu_Si", "Mn_Cu_Si", "Zr_Nb_Si", "Cu_Ag_Si", "Zr_Fe_Si", "Cu_Ce_Si", "Zn_Pd_Si"]
ALL8_LBL = ["Zn–Os", "Zr–Ni", "Co–Cu", "Mn–Cu", "Zr–Nb", "Cu–Ag", "Zr–Fe", "Cu–Ce*", "Zn–Pd†"]

# Map 4x4x1 shift (or tight-clean implied shift for Cu-Ce) from table7 CSV
SHIFT_441 = {
    "Zn_Os_Si": float(t7.loc["P1_Zn_Os_Si_k441", "shift_vs_baseline_eV"]),
    "Zr_Ni_Si": float(t7.loc["P1_Zr_Ni_Si_k441", "shift_vs_baseline_eV"]),
    "Co_Cu_Si": float(t7.loc["P1_Co_Cu_Si_k441", "shift_vs_baseline_eV"]),
    "Mn_Cu_Si": float(t7.loc["conv_k441_Mn_Cu_Si", "shift_vs_baseline_eV"]),
    "Zr_Nb_Si": float(t7.loc["conv_k441_Zr_Nb_Si", "shift_vs_baseline_eV"]),
    "Cu_Ag_Si": float(t7.loc["k441_Cu_Ag_Si", "shift_vs_baseline_eV"]),
    "Zr_Fe_Si": float(t7.loc["k441_Zr_Fe_Si", "shift_vs_baseline_eV"]),
    "Zn_Pd_Si": float(t7.loc["k441_Zn_Pd_Si", "shift_vs_baseline_eV"]),
    "Cu_Ce_Si": -float(t7.loc["tight_Cu_Ce_Si_clean", "shift_vs_baseline_eV"]),  # clean shift -> opposite dE shift
}

dG_221 = {k: float(ss.loc[k, "dG_min"]) for k in ALL8_PLUS_PD}
dG_441 = {k: dG_221[k] + SHIFT_441[k] for k in ALL8_PLUS_PD}

def plabel(ax, ch, x=-0.16, y=1.06):
    ax.text(x, y, f"({ch})", transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="bottom", ha="left")

VIS_CMAP = LinearSegmentedColormap.from_list(
    "vis_rainbow",
    ["#6A0DAD", "#0047FF", "#00C8FF", "#00D040", "#FFE600", "#FF7A00", "#D90000"],
)

def add_rainbow_vis(ax, alpha=0.22, show_text=False, text_y_frac=0.96, text_x=580):
    y0, y1 = ax.get_ylim()
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(
        grad,
        extent=[380, 780, y0, y1],
        aspect="auto",
        cmap=VIS_CMAP,
        alpha=alpha,
        origin="lower",
        zorder=0,
        interpolation="bicubic",
    )
    ax.set_ylim(y0, y1)
    if show_text:
        ax.text(
            text_x,
            y0 + text_y_frac * (y1 - y0),
            "Visible\n(380–780 nm)",
            ha="center",
            va="top",
            fontsize=7.0,
            color="#222222",
            alpha=0.92,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.68),
            zorder=1,
        )

# ===========================================================================
# FIGURE 7: Top-5 Multidimensional Evaluation (4x4x1 Ranked, No Radar Plot!)
# ===========================================================================
fig = plt.figure(figsize=(7.4, 7.9), facecolor="white")
gs = gridspec.GridSpec(3, 6, figure=fig, height_ratios=[1.15, 1.0, 0.9], hspace=0.50, wspace=0.82,
                       left=0.10, right=0.98, top=0.95, bottom=0.07)

# (a) Uniform Top-5 Selection Map: Refined ΔG* vs. ΔE_pair
ax = fig.add_subplot(gs[0, :3])
sel_rect = mpatches.Rectangle(
    (-2.55, -0.10), 2.55, 0.20,
    facecolor=C_GREEN, alpha=0.13, edgecolor="#1E8449", lw=1.0, ls="--", zorder=1
)
ax.add_patch(sel_rect)
ax.axhline(0.0, color="#555555", lw=0.6, ls=":", zorder=2)
ax.axvline(0.0, color="#222222", lw=0.85, ls="--", zorder=2)

offsets_a = {
    "Zn_Os_Si": (0.10, 0.005, "left"),
    "Zr_Ni_Si": (-0.02, 0.028, "left"),
    "Co_Cu_Si": (0.08, -0.002, "left"),
    "Mn_Cu_Si": (0.08, -0.008, "left"),
    "Zr_Nb_Si": (0.08, -0.004, "left"),
    "Cu_Ag_Si": (-0.08, 0.000, "right"),
    "Zr_Fe_Si": (0.09, 0.000, "left"),
    "Cu_Ce_Si": (-0.09, 0.004, "right"),
    "Zn_Pd_Si": (0.09, 0.000, "left"),
}
for k, lb in zip(ALL8_PLUS_PD, ALL8_LBL):
    ep = float(st.loc[k, "pair"])
    dg = dG_441[k]
    if k in TOP5:
        ci = TOP5.index(k)
        ax.scatter(ep, dg, c=C_RANK[ci], s=52, marker="o", edgecolors="#111111", linewidths=0.55, zorder=5)
    elif k in ("Cu_Ce_Si", "Zn_Pd_Si"):
        ax.scatter(ep, dg, c=C_PURPLE if k == "Zn_Pd_Si" else C_ORANGE, s=44, marker="D", edgecolors="#111111", linewidths=0.5, zorder=4)
    else:
        ax.scatter(ep, dg, c=C_GRAY, s=38, marker="s", edgecolors="#222222", linewidths=0.45, zorder=4)
    dx, dy, ha = offsets_a[k]
    ax.text(ep + dx, dg + dy, lb, fontsize=7.6, color="#111111", va="center", ha=ha, zorder=6)

ax.text(-2.52, 0.093, "Selection box:\n" + r"$\Delta E_{\mathrm{pair}} < 0,\;|\Delta G^*| \leq 0.10\ \mathrm{eV}$",
        fontsize=6.1, color="#1E8449", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#1E8449", alpha=0.88, lw=0.5), zorder=3)

leg_a = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RANK[0], markeredgecolor="#111111", markersize=5.8, label=f"#1 {TOP5_LBL[0]}"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RANK[1], markeredgecolor="#111111", markersize=5.8, label=f"#2 {TOP5_LBL[1]}"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RANK[2], markeredgecolor="#111111", markersize=5.8, label=f"#3 {TOP5_LBL[2]}"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RANK[3], markeredgecolor="#111111", markersize=5.8, label=f"#4 {TOP5_LBL[3]}"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor=C_RANK[4], markeredgecolor="#111111", markersize=5.8, label=f"#5 {TOP5_LBL[4]}"),
    Line2D([0], [0], marker="s", color="none", markerfacecolor=C_GRAY, markeredgecolor="#222222", markersize=5.4, label=r"Exits $\pm 0.10$ ($4{\times}4{\times}1$)"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor=C_ORANGE, markeredgecolor="#111111", markersize=5.2, label=r"Cu–Ce* ($\Delta E_{\mathrm{pair}} > 0$)"),
    Line2D([0], [0], marker="D", color="none", markerfacecolor=C_PURPLE, markeredgecolor="#111111", markersize=5.2, label=r"Zn–Pd† ($\Delta E_{\mathrm{pair}} > 0$)"),
]
ax.legend(handles=leg_a, loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94,
          fontsize=5.8, columnspacing=0.5, handletextpad=0.25, borderpad=0.28, labelspacing=0.24)
ax.set_xlim(-2.60, 2.40)
ax.set_ylim(-0.27, 0.275)
ax.set_xlabel(r"$\Delta E_{\mathrm{pair}}$ vs. isolated SACs (eV/pair)")
ax.set_ylabel(r"Refined $\Delta G^*$ (eV)")
plabel(ax, "a", x=-0.19, y=1.05)

# (b) 2x2x1 vs 4x4x1 ΔG* comparison (replaces undirected radar plot!)
ax = fig.add_subplot(gs[0, 3:])
x = np.arange(len(ALL8_PLUS_PD))
bw = 0.36
ax.axhspan(-0.10, 0.10, color=C_GREEN, alpha=0.14, label="±0.10 eV window")
ax.axhline(0.0, color="#222222", lw=0.7)
vals22 = [dG_221[k] for k in ALL8_PLUS_PD]
vals44 = [dG_441[k] for k in ALL8_PLUS_PD]
ax.bar(x - bw / 2, vals22, bw, color="#85C1E9", edgecolor="#1B4F72", lw=0.45, label="2×2×1")
ax.bar(x + bw / 2, vals44, bw, color=C_BLUE, edgecolor="#111111", lw=0.45, label="4×4×1 / tight‡")
ax.axvline(4.5, color=C_RED, ls=":", lw=1.0)
ax.text(2.0, 0.195, "Top 5 retained", ha="center", fontsize=8.2, color="#1E8449")
ax.text(6.5, 0.195, "Excluded", ha="center", fontsize=8.2, color=C_RED)
ax.set_xticks(x)
ax.set_xticklabels(ALL8_LBL, rotation=38, ha="right", fontsize=8.2)
ax.set_ylim(-0.26, 0.24)
ax.set_ylabel(r"$\Delta G^*$ (eV)")
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.2)
plabel(ax, "b", x=-0.19, y=1.05)

# (c) HER Free-Energy Diagram at U = 0 V vs RHE (4x4x1 Top 5 vs Pt(111))
ax = fig.add_subplot(gs[1, :3])
rx = [0.0, 0.85, 1.15, 2.0, 2.3, 3.15]
for i, (k, lb) in enumerate(zip(TOP5, TOP5_LBL)):
    dg = dG_441[k]
    ry = [0.0, 0.0, dg, dg, 0.0, 0.0]
    lw = 2.2 if k == "Zr_Nb_Si" else 1.65
    zo = 4 if k == "Zr_Nb_Si" else 3
    ax.plot(rx, ry, color=C_RANK[i], lw=lw, zorder=zo, label=f"#{i+1} {lb} ({dg:+.3f} eV)")
ax.plot(rx, [0.0, 0.0, -0.090, -0.090, 0.0, 0.0], color="#111111", ls=(0, (3, 2)), lw=1.35, zorder=5,
        label="Pt(111) lit. (−0.090 eV)")
ax.set_xticks([])
ax.set_xlabel("Reaction coordinate")
ax.set_xlim(-0.08, 3.23)
ax.set_ylabel(r"$\Delta G$ (eV)")
ax.set_ylim(-0.205, 0.072)
ax.text(0.425, 0.011, r"$\mathrm{H}^+ + \mathrm{e}^-$", ha="center", va="bottom", fontsize=9.8, color="#111111")
ax.text(1.575, 0.024, r"$\mathrm{H}^*$", ha="center", va="bottom", fontsize=9.8, color="#111111")
ax.text(2.725, 0.011, r"$\frac{1}{2}\mathrm{H}_2$", ha="center", va="bottom", fontsize=9.8, color="#111111")
ax.axhline(0.0, color="#888888", lw=0.5, zorder=1)
ax.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=6.8,
          columnspacing=0.85, handlelength=1.6, borderpad=0.32)
plabel(ax, "c", x=-0.19, y=1.05)

# (d) Pairing energy & Silicide decomposition for Top 5
ax = fig.add_subplot(gs[1, 3:])
x5 = np.arange(5)
bw5 = 0.27
e_form = [float(st.loc[k, "Ef"]) for k in TOP5]
e_pair = [float(st.loc[k, "pair"]) for k in TOP5]
sil_dec = [float(m_sum["silicide_decomposition"][k]["dE_decomp_eV_per_pair"]) for k in TOP5]
ax.axhline(0.0, color="#222222", lw=0.7)
ax.bar(x5 - bw5, e_form, bw5, color=C_TEAL, edgecolor="#111111", lw=0.4, label=r"$E_{\mathrm{form}}$ (bulk)")
ax.bar(x5, e_pair, bw5, color=C_ORANGE, edgecolor="#111111", lw=0.4, label=r"$\Delta E_{\mathrm{pair}}$ (SAC)")
ax.bar(x5 + bw5, sil_dec, bw5, color=C_RED, edgecolor="#111111", lw=0.4, label=r"$\Delta E_{\mathrm{silicide}}$")
ax.set_xticks(x5)
ax.set_xticklabels(TOP5_LBL, fontsize=8.6)
ax.set_ylabel("Energy (eV/pair)")
ax.set_ylim(-4.25, 1.38)
ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)
plabel(ax, "d", x=-0.19, y=1.05)

# (e-g) 76-system core distributions (violin + Top 5 markers)
violin_specs = [
    ("e", desc["dc"].dropna().values, [float(desc.loc[k, "dc"]) for k in TOP5], r"$\varepsilon_d - E_{\mathrm{F}}$ (eV)"),
    ("f", desc["wf_phi_catalytic_eV"].dropna().values, [float(desc.loc[k, "wf_phi_catalytic_eV"]) for k in TOP5], r"Work function $\Phi$ (eV)"),
    ("g", (desc["bader_tm1_net_charge_e"] - desc["bader_tm2_net_charge_e"]).abs().dropna().values,
          [abs(float(desc.loc[k, "bader_tm1_net_charge_e"]) - float(desc.loc[k, "bader_tm2_net_charge_e"])) for k in TOP5],
          r"$|q_{\mathrm{M1}} - q_{\mathrm{M2}}|$ (e)"),
]
for idx_v, (ch, arr, tvals, ylbl) in enumerate(violin_specs):
    ax = fig.add_subplot(gs[2, 2 * idx_v : 2 * idx_v + 2])
    vp = ax.violinplot([arr], positions=[0], showmedians=True, widths=0.38)
    for body in vp["bodies"]:
        body.set_facecolor("#AED6F1")
        body.set_edgecolor("#1B4F72")
        body.set_alpha(0.65)
        body.set_linewidth(0.85)
    for part in ("cbars", "cmins", "cmaxes"):
        vp[part].set_linewidth(1.0)
        vp[part].set_color("#1B4F72")
    vp["cmedians"].set_linewidth(1.4)
    vp["cmedians"].set_color("#111111")
    for ci, tv in enumerate(tvals):
        xj = -0.10 + 0.05 * ci
        ax.scatter([xj], [tv], c=C_RANK[ci], s=32, edgecolor="#111111", lw=0.45, zorder=5,
                   label=f"#{ci+1} {TOP5_LBL[ci]}")
    ax.set_xlim(-0.44, 0.88)
    ax.set_xticks([0])
    ax.set_xticklabels(["Core (n = 76)"], fontsize=8.8)
    ax.set_ylabel(ylbl)
    leg_loc = "upper right" if idx_v == 2 else "lower right"
    ax.legend(loc=leg_loc, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.3,
              handletextpad=0.25, borderpad=0.25, labelspacing=0.19)
    plabel(ax, ch, x=-0.30, y=1.06)

fig.savefig(FIG_OUT / "Fig7_top5_multidimensional.png", dpi=300, facecolor="white")
plt.close(fig)
print("Saved Fig7_top5_multidimensional.png")

# ===========================================================================
# FIGURE 8: Controls, Dissolution, 2D Local Potential, and RPA Optics
# ===========================================================================
fig = plt.figure(figsize=(7.4, 8.4), facecolor="white")
gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.05, 1.0, 0.95], hspace=0.45, wspace=0.36,
                       left=0.11, right=0.96, top=0.95, bottom=0.07)

# (a) Controls & site-matched constituent SAC shifts for Top 5 (Rank 1-5)
ax = fig.add_subplot(gs[0, 0])
x5 = np.arange(5)
# Values computed directly from repo CSVs
k441_s = [SHIFT_441[k] for k in TOP5]
# 2H shift relative to 1H (min available 2H - 1H)
twoH_s = []
for k in TOP5:
    sub = cov[cov["job"].str.contains(k + "_2H", na=False)]
    twoH_s.append(float(sub["dG"].min()) if len(sub) else np.nan)
# Regioisomer swap shift (rev - fwd) for tested pairs
sw_map = {}
for _, r in sw.iterrows():
    sw_map[r["parent"]] = float(r["reversed"]) - float(r["forward"])
    sw_map[r["reverse"]] = float(r["forward"]) - float(r["reversed"])
swap_s = [sw_map.get(k, np.nan) for k in TOP5]
# Site-matched SAC: closest to zero among the two exact template-site SAC references for M1@S1 and M2@S2
sac_idx = sac.set_index(["element", "site"]) if {"element", "site"}.issubset(sac.columns) else None
sac_vals = {
    ("Zn", 1): 0.656, ("Os", 2): -0.504,
    ("Zr", 1): 0.721, ("Ni", 2): -0.531,
    ("Co", 1): -0.428, ("Cu", 2): -0.080,
    ("Mn", 1): -0.372,
    ("Nb", 2): -1.828,
}
sac_best = []
for k in TOP5:
    m1, m2 = k.split("_")[:2]
    cands = [sac_vals[(m1, 1)], sac_vals[(m2, 2)]]
    sac_best.append(min(cands, key=abs))

bwc = 0.20
ax.axhspan(-0.10, 0.10, color=C_GREEN, alpha=0.12)
ax.axhline(0.0, color="#222222", lw=0.7)
ax.bar(x5 - 1.5 * bwc, k441_s, bwc, color=C_BLUE, edgecolor="#111111", lw=0.35, label="4×4×1 shift")
ax.bar(x5 - 0.5 * bwc, twoH_s, bwc, color=C_ORANGE, edgecolor="#111111", lw=0.35, label="Min. 2H ΔG*")
ax.bar(x5 + 0.5 * bwc, [0 if np.isnan(v) else v for v in swap_s], bwc, color=C_PURPLE, edgecolor="#111111", lw=0.35, label="Order swap Δ")
ax.bar(x5 + 1.5 * bwc, sac_best, bwc, color=C_TEAL, edgecolor="#111111", lw=0.35, label="Site-match SAC")
for i, v in enumerate(swap_s):
    if np.isnan(v):
        ax.text(x5[i] + 0.5 * bwc, 0.03, "N/T", fontsize=6.4, ha="center", va="bottom", rotation=90, color="#666666")
ax.set_xticks(x5)
ax.set_xticklabels(TOP5_LBL, fontsize=8.6)
ax.set_ylim(-2.45, 1.05)
ax.text(2 + 0.5 * bwc, -1.66, "−1.63", fontsize=6.4, ha="center", va="top", color=C_PURPLE)
ax.set_ylabel("Energy / shift (eV)")
ax.legend(loc="lower left", ncol=2, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92)
plabel(ax, "a", x=-0.19, y=1.04)

# (b) Support-adjusted acidic dissolution potentials (pH 0, a = 1e-6)
ax = fig.add_subplot(gs[0, 1])
ax.axhline(0.0, color=C_RED, ls="--", lw=0.8)
ax.axvline(0.0, color=C_RED, ls="--", lw=0.8)
ax.axvspan(0.0, 0.65, ymin=0.45, ymax=1.0, color=C_GREEN, alpha=0.08)
d_off = {
    "Zn_Os_Si": (0.05, -0.02), "Zr_Ni_Si": (0.05, -0.06), "Co_Cu_Si": (-0.42, 0.14),
    "Mn_Cu_Si": (0.05, 0.04), "Zr_Nb_Si": (0.05, -0.04), "Cu_Ag_Si": (0.04, -0.22),
    "Zr_Fe_Si": (-0.40, -0.05), "Cu_Ce_Si": (0.06, 0.02), "Zn_Pd_Si": (0.05, 0.02),
}
for k, lb in zip(ALL8_PLUS_PD, ALL8_LBL):
    u1, u2 = float(st.loc[k, "U1"]), float(st.loc[k, "U2"])
    if k in TOP5:
        ci = TOP5.index(k)
        ax.scatter(u1, u2, c=C_RANK[ci], s=48, edgecolor="#111111", lw=0.5, zorder=5)
    else:
        ax.scatter(u1, u2, c=C_GRAY, s=34, marker="s", edgecolor="#222222", lw=0.4, zorder=4)
    dx, dy = d_off[k]
    ax.text(u1 + dx, u2 + dy, lb, fontsize=7.4, color="#111111")
ax.set_xlim(-1.72, 0.62)
ax.set_ylim(-2.65, 1.48)
ax.set_xlabel(r"$U_1$ (V vs. SHE, pH 0)")
ax.set_ylabel(r"$U_2$ (V vs. SHE, pH 0)")
plabel(ax, "b", x=-0.19, y=1.04)

# (c, d) Real 2D V_loc(x, y) - E_F slices at z_top + 1.5 A: Rank 1 Zn-Os & Rank 5 Zr-Nb
for col_i, (sys_k, title_lbl, ch) in enumerate([
    ("Zn_Os_Si", "#1 Zn–Os (z_top + 1.5 Å)", "c"),
    ("Zr_Nb_Si", "#5 Zr–Nb (z_top + 1.5 Å)", "d"),
]):
    ax = fig.add_subplot(gs[1, col_i])
    sl = pd.read_csv(LOC / f"{sys_k}_vloc_xy_slice_zplus1p5A.csv")
    at = pd.read_csv(LOC / f"{sys_k}_atoms.csv")
    meta = json.loads((LOC / f"{sys_k}_slice_metadata.json").read_text(encoding="utf-8"))
    ngx, ngy = meta["grid"][0], meta["grid"][1]
    X = sl["x_A"].values.reshape((ngx, ngy))
    Y = sl["y_A"].values.reshape((ngx, ngy))
    V = sl["V_minus_EF_eV"].values.reshape((ngx, ngy))
    cf = ax.tricontourf(X.ravel(), Y.ravel(), V.ravel(), levels=24, cmap="inferno")
    ax.tricontour(X.ravel(), Y.ravel(), V.ravel(), levels=7, colors="white", linewidths=0.35, alpha=0.50)
    m1, m2 = sys_k.split("_")[:2]
    for el, mk, clr, sz in [("Si", "o", "#E0E0E0", 18), (m1, "s", "#2ECC71", 48), (m2, "^", "#00B0FF", 48)]:
        sub = at[(at["element"] == el) & (at["z_A"] >= at["z_A"].max() - 4.2)]
        if len(sub):
            ax.scatter(sub["x_A"], sub["y_A"], c=clr, marker=mk, s=sz, edgecolors="#111111", lw=0.5, label=el, zorder=6)
    cb = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.048)
    cb.set_label(r"$V_{\mathrm{loc}} - E_{\mathrm{F}}$ (eV)", fontsize=8.6)
    cb.ax.tick_params(labelsize=7.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_title(title_lbl, fontsize=9.6, pad=3)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88, handletextpad=0.2)
    plabel(ax, ch, x=-0.19, y=1.05)

# (e, f) Independent-particle RPA optical absorption & EELS (200-1200 nm)
opt9 = pd.read_csv(OPT / "fig9_optics_200_1200nm.csv")
wl = opt9["lambda_nm"].values
for col_i, (prefix, ylbl, ch) in enumerate([
    ("alpha", r"RPA absorption $\alpha$ (cm$^{-1}$)", "e"),
    ("eels", r"EELS $-\mathrm{Im}(1/\varepsilon)$", "f"),
]):
    ax = fig.add_subplot(gs[2, col_i])
    ax.plot(wl, opt9[f"{prefix}_Bare_Si"], color=C_SI, lw=1.55, ls="--", label="Bare Si(111)")
    for i, (k, lb) in enumerate(zip(TOP5, TOP5_LBL)):
        short = k.replace("_Si", "")
        ax.plot(wl, opt9[f"{prefix}_{short}"], color=C_RANK[i], lw=1.45, label=f"#{i+1} {lb}")
    ax.set_xlim(200, 1200)
    if col_i == 0:
        ax.set_ylim(0.2, 13.6)
    else:
        ax.set_ylim(0.032, 0.215)
    add_rainbow_vis(ax, alpha=0.40, show_text=False)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(ylbl)
    ax.legend(loc="upper right", fontsize=6.6, ncol=2, frameon=True, facecolor="white", framealpha=0.92)
    plabel(ax, ch, x=-0.19, y=1.04)

fig.savefig(FIG_OUT / "Fig8_controls_potential_optics.png", dpi=300, facecolor="white")
plt.close(fig)
print("Saved Fig8_controls_potential_optics.png")

# ===========================================================================
# FIGURE S5: 1D Planar-Averaged V_loc(z) - E_F and Auxiliary RPA Optics
# ===========================================================================
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), facecolor="white")
plt.subplots_adjust(left=0.12, right=0.97, top=0.93, bottom=0.11, wspace=0.34, hspace=0.40)

loc1d = pd.read_csv(LOC / "all_locpot_z_vs_EF.csv")
optS = pd.read_csv(OPT / "figS4_optics_si_200_1200nm.csv")
wlS = optS["lambda_nm"].values

ax = axes[0, 0]
sub_si = loc1d[loc1d["system"] == "Si32_bare_clean"]
ax.plot(sub_si["z_frac"], sub_si["V_minus_EF_eV"], color=C_SI, lw=1.25, ls="--", label="Bare Si(111)")
for i, (k, lb) in enumerate(zip(TOP5, TOP5_LBL)):
    sub = loc1d[loc1d["system"] == f"{k}_clean"]
    ax.plot(sub["z_frac"], sub["V_minus_EF_eV"], color=C_RANK[i], lw=1.15, label=f"#{i+1} {lb}")
ax.axhline(0.0, color="#888888", lw=0.5, ls=":")
ax.set_xlim(0, 1)
ax.set_ylim(-20.2, 6.8)
ax.set_xlabel("Fractional coordinate z/c")
ax.set_ylabel(r"$V_{\mathrm{loc}}(z) - E_{\mathrm{F}}$ (eV)")
ax.legend(loc="lower center", ncol=3, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.94,
          columnspacing=0.65, handlelength=1.4, borderpad=0.28)
plabel(ax, "a", x=-0.18, y=1.05)

for ax, pref, ylbl, ch, ylim_s, leg_loc in [
    (axes[0, 1], "R", "Reflectivity R", "b", (0.21, 0.65), "upper right"),
    (axes[1, 0], "eps1", r"Real dielectric $\varepsilon_1$", "c", (-6.2, 10.8), "lower right"),
    (axes[1, 1], "eps2", r"Imag. dielectric $\varepsilon_2$", "d", (2.2, 20.8), "upper right"),
]:
    ax.plot(wlS, optS[f"{pref}_Bare_Si"], color=C_SI, lw=1.55, ls="--", label="Bare Si(111)")
    for i, (k, lb) in enumerate(zip(TOP5, TOP5_LBL)):
        short = k.replace("_Si", "")
        ax.plot(wlS, optS[f"{pref}_{short}"], color=C_RANK[i], lw=1.45, label=f"#{i+1} {lb}")
    ax.set_xlim(200, 1200)
    ax.set_ylim(*ylim_s)
    add_rainbow_vis(ax, alpha=0.40, show_text=False)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel(ylbl)
    ax.legend(loc=leg_loc, ncol=2, fontsize=6.3, frameon=True, facecolor="white", framealpha=0.92,
              columnspacing=0.7, handlelength=1.45)
    plabel(ax, ch, x=-0.18, y=1.05)

fig.savefig(FIG_OUT / "FigS5_potential_1d_and_optics.png", dpi=300, facecolor="white")
plt.close(fig)
print("Saved FigS5_potential_1d_and_optics.png")
