#!/usr/bin/env python3
"""Figures from the result tables written by analysis.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_utils as sp

BASE = Path(__file__).resolve().parent
RES = Path("results")
FIG = Path("figures")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.0, "axes.titlesize": 10.0, "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2, "ytick.labelsize": 8.2, "legend.fontsize": 7.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

NAVY, TEAL, CORAL, AMBER, SLATE, BLUE = "#1B365D", "#0E7C7B", "#D1495B", "#D9822B", "#5C6B73", "#2B6CB0"

gdf, W, A, coords_km = sp.load_korea_229_gis()
df229 = pd.read_csv(RES / "districts_229_2020_commute_mig_master.csv", dtype={"sigungu_cd": str})
df229["sigungu_cd"] = df229["sigungu_cd"].str.zfill(5)
gdf = gdf.merge(df229.drop(columns=["sido_cd", "sigungu_nm", "region", "cx_km", "cy_km"], errors="ignore"),
                on="sigungu_cd", how="left")

grav = pd.read_csv(RES / "table1_ppml_od_gravity_models.csv")
net = pd.read_csv(RES / "table_s1_provincial_net_migration_2020.csv")
mor = pd.read_csv(RES / "spatial_autocorrelation_lisa_229.csv")
effA = pd.read_csv(RES / "table2b_modelA_commute_sdm_effects.csv")
effB = pd.read_csv(RES / "table3b_modelB_inmig_sdm_effects.csv")
mgA = pd.read_csv(RES / "table4a_mgwr_commute.csv")
mgB = pd.read_csv(RES / "table4b_mgwr_inmig.csv")

def save_fig(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf")

# ==============================================================================
# FIG 1: PPML Gravity Asymmetry & 17-Province Youth vs Older Net Migration Rates
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), gridspec_kw={"width_ratios": [1.0, 1.25]})
fig.subplots_adjust(wspace=0.34, bottom=0.18)

g20 = grav[grav["year"] == 2020].copy()
c_map = {"All": "All (5+)", "Youth_20_34": "Youth\n(20–34)", "Prime_35_49": "Prime\n(35–49)", "Older_50p": "Older\n(50+)"}
x = np.arange(len(g20))
w = 0.34
b1 = ax1.bar(x - w / 2, -g20["fe_log_dist"], width=w, color=NAVY, label="Distance Decay (−β log dist)")
b2 = ax1.bar(x + w / 2, g20["sma_asymmetry_irr"], width=w, color=CORAL, label="Capital Region in/out rate ratio (gravity model)")
ax1.axhline(1.0, color="#666666", ls=":", lw=1.0)
for xi, v1, v2 in zip(x, -g20["fe_log_dist"], g20["sma_asymmetry_irr"]):
    ax1.text(xi - w / 2, v1 + 0.05, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    ax1.text(xi + w / 2, v2 + 0.05, f"{v2:.2f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=CORAL)
ax1.set_xticks(x)
ax1.set_xticklabels([c_map.get(c, c) for c in g20["cohort"]], fontsize=8.4)
ax1.set_ylabel("PPML Gravity Parameter / Incidence Rate Ratio")
ax1.set_ylim(0, max((-g20["fe_log_dist"]).max(), g20["sma_asymmetry_irr"].max()) * 1.22)
ax1.set_title("A. 2020 distance decay and Capital Region in/out ratio", loc="left", fontweight="bold", pad=8)
ax1.grid(axis="y", alpha=0.25, ls="--")
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

# Panel B: 17-Province Net Migration Rate (Youth 20-34 vs Older 50+)
net_p = net.sort_values("net_rate_Youth_20_34_pct", ascending=True).reset_index(drop=True)
yp = np.arange(len(net_p))
h = 0.36
ax2.axvline(0, color="#333333", lw=1.0, ls="--")
ax2.barh(yp + h / 2, net_p["net_rate_Youth_20_34_pct"], height=h, color=CORAL, alpha=0.88, label="Youth (Age 20–34) Net Rate (%)")
ax2.barh(yp - h / 2, net_p["net_rate_Older_50p_pct"], height=h, color=TEAL, alpha=0.88, label="Older Adults (Age 50+) Net Rate (%)")
ax2.set_yticks(yp)
ax2.set_yticklabels(net_p["province"], fontsize=8.0)
ax2.set_xlabel("5-Year Inter-Provincial Net Migration Rate (% of Cohort Population)")
ax2.set_title("B. 2020 net migration by age group, 17 provinces", loc="left", fontweight="bold", pad=8)
ax2.grid(axis="x", alpha=0.25, ls=":")
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

save_fig(fig, "Fig1_Gravity_and_Net_Migration")

# ==============================================================================
# FIG 2: 229-District Choropleth Maps (Commute Time, LISA, 5-Yr In-Migration)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.4, 6.2))
fig.subplots_adjust(wspace=0.06, bottom=0.12)

m_cm = mor[mor["col"] == "comm_min"].iloc[0]
m_mg = mor[mor["col"] == "mig5_prov_pct"].iloc[0]

c_lo, c_hi = np.percentile(gdf["bym2_comm"].dropna(), [2, 98])
sp.plot_korea_map(
    axes[0], gdf, "bym2_comm",
    title=f"A. 2020 BYM2 Mean Commute Time (min)\nGlobal Moran's I = {m_cm['moran_i']:.3f} (p = {m_cm['p_perm']:.3f})",
    cmap="RdYlBu_r", vmin=c_lo, vmax=c_hi, cbar_label="Mean Commute (min)", seoul_inset=True
)

lisa_colors = {"HH": "#C0392B", "LL": "#2471A3", "HL": "#F39C12", "LH": "#76D7C4", "NS": "#E5E7E9"}
sp.plot_korea_map(
    axes[1], gdf, "lisa_comm_min",
    title=f"B. LISA Clusters (Commute Time)\nHH={int(m_cm['n_hh'])}, LL={int(m_cm['n_ll'])}, HL={int(m_cm['n_hl'])}, LH={int(m_cm['n_lh'])} (p < 0.05)",
    seoul_inset=True, categorical=True, cat_colors=lisa_colors, cat_order=["HH", "LL", "HL", "LH", "NS"]
)
lisa_handles = [
    mpatches.Patch(facecolor=lisa_colors["HH"], edgecolor="#444", label=f"High–High Hotspot (n={int(m_cm['n_hh'])})"),
    mpatches.Patch(facecolor=lisa_colors["LL"], edgecolor="#444", label=f"Low–Low Coldspot (n={int(m_cm['n_ll'])})"),
    mpatches.Patch(facecolor=lisa_colors["HL"], edgecolor="#444", label=f"High–Low Outlier (n={int(m_cm['n_hl'])})"),
    mpatches.Patch(facecolor=lisa_colors["LH"], edgecolor="#444", label=f"Low–High Outlier (n={int(m_cm['n_lh'])})"),
    mpatches.Patch(facecolor=lisa_colors["NS"], edgecolor="#444", label="Not Significant (p ≥ 0.05)"),
]
axes[1].legend(handles=lisa_handles, loc="upper center", bbox_to_anchor=(0.5, -0.01),
               ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.6)

mg_lo, mg_hi = np.percentile(gdf["bym2_mig"].dropna(), [2, 98])
sp.plot_korea_map(
    axes[2], gdf, "bym2_mig",
    title=f"C. 2020 BYM2 in-migration from another district (%)\nGlobal Moran's I = {m_mg['moran_i']:.3f} (p = {m_mg['p_perm']:.3f})",
    cmap="YlGnBu", vmin=mg_lo, vmax=mg_hi, cbar_label="In-migration from another district (%)", seoul_inset=True
)

save_fig(fig, "Fig2_Commute_and_InMigration_Maps")

# ==============================================================================
# FIG 3: SDM LeSage-Pace Direct vs Indirect Spillovers
# ==============================================================================
LBL = {
    "outcomm_pct": "Out-Commuting Share (%)",
    "transit_pct": "Public Transit Share (%)",
    "log_pop_dens": "Log Pop. Density (/km²)",
    "college_pct": "College Educated (%)",
    "youth_pct": "Youth Share 20–34 (%)",
    "is_seoul": "Seoul Core (25 Gu)",
    "is_ring": "Incheon–Gyeonggi Ring",
}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))
fig.subplots_adjust(wspace=0.44, bottom=0.18)

for ax, df_e, ttl, xl in [
    (ax1, effA, "A. SDM effects on Mean Commute Time (min)", "Marginal Effect (min per unit X)"),
    (ax2, effB, "B. SDM effects on in-migration from another district (%)", "Marginal Effect (pp per unit X)"),
]:
    df_p = df_e.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_p))
    off = 0.22
    ax.axvline(0, color="#333333", lw=1.0, ls="--", zorder=1)
    ax.errorbar(df_p["direct"], y_pos + off,
                xerr=[np.maximum(df_p["direct"] - df_p["direct_lo"], 0), np.maximum(df_p["direct_hi"] - df_p["direct"], 0)],
                fmt="o", color=NAVY, ecolor=NAVY, capsize=3, lw=1.5, ms=5.5, label="Direct Effect (Own District)", zorder=3)
    ax.errorbar(df_p["indirect"], y_pos,
                xerr=[np.maximum(df_p["indirect"] - df_p["indirect_lo"], 0), np.maximum(df_p["indirect_hi"] - df_p["indirect"], 0)],
                fmt="s", color=CORAL, ecolor=CORAL, capsize=3, lw=1.5, ms=5.2, label="Indirect Effect (Neighbor Spillover)", zorder=3)
    ax.errorbar(df_p["total"], y_pos - off,
                xerr=[np.maximum(df_p["total"] - df_p["total_lo"], 0), np.maximum(df_p["total_hi"] - df_p["total"], 0)],
                fmt="^", color=TEAL, ecolor=TEAL, capsize=3, lw=1.4, ms=5.2, label="Total Effect (Direct + Indirect)", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([LBL.get(f, f) for f in df_p["feature"]], fontsize=8.4)
    ax.set_xlabel(xl)
    ax.set_title(ttl, loc="left", fontweight="bold", pad=8)
    ax.grid(axis="x", alpha=0.25, ls=":")

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.01),
           ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=8.3)
save_fig(fig, "Fig3_SDM_Effects")

# ==============================================================================
# FIG 4: MGWR Multiscale Bandwidths & Local Coefficient Maps
# ==============================================================================
fig = plt.figure(figsize=(15.4, 5.8))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.14)
ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

mA_s = mgA[mgA["feature"] != "Intercept"].copy()
mA_s["lbl"] = "Comm: " + mA_s["feature"].map(lambda k: LBL.get(k, k))
mB_s = mgB[mgB["feature"] != "Intercept"].copy()
mB_s["lbl"] = "InMig: " + mB_s["feature"].map(lambda k: LBL.get(k, k))
m_all = pd.concat([mA_s, mB_s], ignore_index=True).sort_values("bandwidth_nn", ascending=True)

reg_col = {"Local": CORAL, "Regional": AMBER, "Global": NAVY}
yp = np.arange(len(m_all))
ax0.barh(yp, m_all["bandwidth_nn"], color=[reg_col.get(r, SLATE) for r in m_all["scale_regime"]], edgecolor="white", height=0.70)
ax0.axvline(229 * 0.45, color=CORAL, ls=":", lw=1.0, alpha=0.8)
ax0.axvline(229 * 0.85, color=NAVY, ls=":", lw=1.0, alpha=0.8)
for i, bw in enumerate(m_all["bandwidth_nn"]):
    ax0.text(bw + 3.0, i, f"{int(bw)} ({bw/229*100:.0f}%)", va="center", fontsize=7.3, fontweight="bold", color="#222")
ax0.set_yticks(yp)
ax0.set_yticklabels(m_all["lbl"], fontsize=7.6)
ax0.set_xlim(0, 278)
ax0.set_xlabel("MGWR Adaptive Bandwidth (Nearest Districts / 229)")
ax0.set_title("A. MGWR Spatial Scale Regimes", loc="left", fontweight="bold", pad=8)
ax0.legend(handles=[
    mpatches.Patch(facecolor=CORAL, label="Local (<45%)"),
    mpatches.Patch(facecolor=AMBER, label="Regional (45–85%)"),
    mpatches.Patch(facecolor=NAVY, label="Global (≥85%)"),
], loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.3)

# Pick the richest locally varying MGWR surface for B & C (Commute local R2 + InMig Youth slope or Commute Out-Comm slope)
r2_lo, r2_hi = np.percentile(gdf["mgwrA_local_r2"].dropna(), [2, 98])
sp.plot_korea_map(
    ax1, gdf, "mgwrA_local_r2",
    title="B. MGWR local R² (commute time)",
    cmap="YlGnBu", vmin=max(0.0, r2_lo), vmax=min(1.0, r2_hi),
    cbar_label="Local R²", seoul_inset=True
)

b_oc = gdf["mgwrA_b_outcomm"].dropna()
b_lo, b_hi = np.percentile(b_oc, [2, 98])
sp.plot_korea_map(
    ax2, gdf, "mgwrA_b_outcomm",
    title="C. MGWR Local Slope: Out-Commuting → Time\n(Minutes per +1 SD Out-Commuting %)",
    cmap="RdYlBu_r", vmin=b_lo, vmax=b_hi,
    cbar_label="Local β (min / SD)", seoul_inset=True
)

save_fig(fig, "Fig4_MGWR")
print("=== FIGURES COMPLETE ===")
