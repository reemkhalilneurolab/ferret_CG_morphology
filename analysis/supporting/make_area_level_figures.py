"""Figures for the area-level analysis (run run_area_level_analysis.py first).

area_comparison.png   the four groups compared descriptor by descriptor, the
                      variance each contrast explains, and the cross-validated
                      confusion matrix.
principal_axes.png    how many axes carry 80% of the variance in each
                      representation, what loads on them, and which of them
                      separate the groups.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PLOTS

SRC = PLOTS / "area_level"
GROUPS = ["V1/V2", "PMLS", "PLLS", "21a"]
COLOUR = {"V1/V2": "#2c7fb8", "PMLS": "#d95f0e", "PLLS": "#31a354", "21a": "#984ea3"}
NAMES = {"Tortuosity": "Tortuosity", "Branching_Pattern": "Branching Pattern",
         "Wiring": "Wiring", "Flux": "Flux", "Leaf": "Leaf Index",
         "Spread": "Spread", "Energy": "Energy"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def panel_letter(ax, letter, dx=-0.02, dy=1.04):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=14, fontweight="bold",
            va="bottom", ha="right")


# ------------------------------------------------------------ area comparison
medians = pd.read_csv(SRC / "per_neuron_descriptor_medians.csv", index_col=0)
classes = pd.read_csv(PLOTS.parent / "neuron_class_df.csv").set_index("neuron_name")
from neurotopo.area_labels import infer_area_label
area = pd.Series([infer_area_label(n) for n in medians.index], index=medians.index)
area = area.where(area.isin(["PMLS", "PLLS", "21A"]), "V1/V2").replace({"21A": "21a"})
tests = pd.read_csv(SRC / "per_descriptor_area_tests.csv").set_index("descriptor")
pairwise = pd.read_csv(SRC / "permanova_pairwise.csv")
omnibus = pd.read_csv(SRC / "permanova_omnibus.csv")

fig = plt.figure(figsize=(11, 9.2))
grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.45)
rng = np.random.default_rng(1)
for k, d in enumerate(NAMES):
    ax = fig.add_subplot(grid[k // 4, k % 4])
    data = [medians.loc[area == g, d].to_numpy() for g in GROUPS]
    box = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False,
                     medianprops={"color": "black", "linewidth": 1.4})
    for patch, g in zip(box["boxes"], GROUPS):
        patch.set_facecolor(COLOUR[g]); patch.set_alpha(0.35); patch.set_edgecolor(COLOUR[g])
    for i, (values, g) in enumerate(zip(data, GROUPS), start=1):
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(values)), values, s=7,
                   color=COLOUR[g], alpha=0.75, linewidths=0, zorder=3)
    if d in ("Energy", "Spread", "Flux"):
        ax.set_yscale("log")
    ax.set_xticks(range(1, 5), GROUPS, fontsize=8)
    p = tests.loc[d, "three_areas_KW_p_on_medians"]
    ax.set_title(f"{NAMES[d]}\namong the three areas: p = {p:.2f}", fontsize=9)
    if k == 0:
        panel_letter(ax, "a", dx=-0.18)
ax = fig.add_subplot(grid[1, 3])
ax.axis("off")
ax.text(0, 0.95, "Per-neuron median of each\ndescriptor. Every point is\none neuron.\n\n"
        "p: Kruskal-Wallis test among\nPMLS, PLLS and area 21a\n(uncorrected; none is below\n"
        "0.05, and none survives\ncorrection).", va="top", fontsize=8.5, color="#333333")

# variance explained by each contrast, combined descriptor distance
ax = fig.add_subplot(grid[2, 0:2])
desc = pairwise[pairwise["representation"].str.startswith("descriptors")]
om = omnibus[omnibus["representation"] == "descriptors, detection-weighted"]
rows = [("V1/V2 vs all extrastriate", om.iloc[0]["R2"], om.iloc[0]["p"], "#555555")]
for _, r in desc.iterrows():
    other = r["pair"].split(" vs ")[1]
    colour = COLOUR[other] if r["pair"].startswith("V1/V2") else "#bbbbbb"
    rows.append((r["pair"], r["R2"], r["p_BH"], colour))
rows.insert(4, ("among PMLS, PLLS, 21a", om.iloc[2]["R2"], om.iloc[2]["p"], "#bbbbbb"))
labels = [r[0] for r in rows][::-1]
ax.barh(labels, [100 * r[1] for r in rows][::-1], color=[r[3] for r in rows][::-1], height=0.65)
for y, r in enumerate(rows[::-1]):
    text = "p < 0.001" if r[2] < 0.001 else f"p = {r[2]:.2f} (n.s.)"
    ax.text(100 * r[1] + 0.6, y, f"{100 * r[1]:.1f}%   {text}", va="center", fontsize=8)
ax.axhline(3.5, color="#999999", lw=0.6, ls=":")
ax.set_xlim(0, 40)
ax.set_xlabel("Variance explained by the grouping (PERMANOVA R², %)")
ax.set_title("Combined descriptor distance", fontsize=9)
panel_letter(ax, "b", dx=-0.42)

# confusion matrix, four groups
ax = fig.add_subplot(grid[2, 2:4])
conf = pd.read_csv(SRC / "confusion_four_groups_descriptors_lda.csv", index_col=0)
image = ax.imshow(conf.to_numpy(), cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        v = conf.iloc[i, j]
        ax.text(j, i, f"{100 * v:.0f}%", ha="center", va="center",
                color="white" if v > 0.55 else "black", fontsize=9)
ax.set_xticks(range(4), GROUPS); ax.set_yticks(range(4), GROUPS)
ax.set_xlabel("Assigned by the classifier"); ax.set_ylabel("True group")
acc = pd.read_csv(SRC / "discriminant_cross_validated.csv")
a4 = acc[(acc["task"] == "four groups") & acc["classifier"].str.contains("7 per-neuron")].iloc[0]
ax.set_title(f"Cross-validated discriminant analysis, seven descriptors\n"
             f"balanced accuracy {100 * a4.balanced_accuracy:.0f}% (chance 25%)", fontsize=9)
for s in ax.spines.values():
    s.set_visible(False)
panel_letter(ax, "c", dx=-0.42, dy=1.08)
fig.savefig(SRC / "area_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- principal axes
var_m = pd.read_csv(SRC / "morphometric_pca_variance.csv")
var_d = pd.read_csv(SRC / "descriptor_pcoa_variance.csv")
load_m = pd.read_csv(SRC / "morphometric_pca_loadings.csv", index_col=0)
load_d = pd.read_csv(SRC / "descriptor_pcoa_axis_correlations.csv", index_col=0)
axes_t = pd.read_csv(SRC / "principal_axes_area_tests.csv")

fig = plt.figure(figsize=(11, 10.5))
grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1, 1.45],
                        hspace=0.32, wspace=0.42)
ax = fig.add_subplot(grid[0, 0])
ax.plot(var_m["component"][:15], var_m["cumulative_%"][:15], "o-", color="#b2182b",
        ms=4, label=f"Standard morphometrics (PCA): {load_m.shape[1]} components")
ax.plot(var_d["axis"][:15], var_d["cumulative_%"][:15], "s-", color="#2166ac",
        ms=4, label=f"Topological descriptors (PCoA): {load_d.shape[1]} axes")
ax.axhline(80, color="#777777", lw=0.8, ls="--")
ax.text(15, 81, "80%", ha="right", va="bottom", fontsize=8, color="#555555")
ax.set_xlabel("Number of components"); ax.set_ylabel("Cumulative variance (%)")
ax.set_ylim(0, 100); ax.set_xticks(range(1, 16, 2))
ax.legend(frameon=False, fontsize=8, loc="lower right")
panel_letter(ax, "a", dx=-0.12)

ax = fig.add_subplot(grid[0, 1])
x = np.arange(len(axes_t))
labels = axes_t["axis"].tolist()
ax.bar(x - 0.2, axes_t["tier_rank_biserial_r"].abs(), width=0.4, color="#555555",
       label="V1/V2 vs extrastriate: |rank-biserial r|")
ax2 = ax.twinx()
ax2.bar(x + 0.2, -np.log10(axes_t["three_areas_KW_p"]), width=0.4, color="#e08214",
        label="among PMLS, PLLS, 21a: −log10 p")
ax2.axhline(-np.log10(0.05), color="#e08214", lw=0.8, ls=":")
ax2.spines["right"].set_visible(True); ax2.set_ylim(0, 4)
ax2.set_ylabel("−log10 p (uncorrected)", color="#b35806")
for i, row in axes_t.iterrows():
    if row["tier_p_BH"] < 0.05:
        ax.text(i - 0.2, abs(row["tier_rank_biserial_r"]) + 0.005, "*", ha="center", fontsize=11)
    if row["three_areas_KW_p_BH"] < 0.05:
        ax2.text(i + 0.2, -np.log10(row["three_areas_KW_p"]) + 0.05, "*", ha="center",
                 fontsize=11, color="#b35806")
ax.set_xticks(x, labels, rotation=60, fontsize=8); ax.set_ylim(0, 1.05)
ax.set_ylabel("|rank-biserial r|")
ax.axvline(load_m.shape[1] - 0.5, color="#999999", lw=0.6)
handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
ax.legend(handles, [h.get_label() for h in handles], frameon=False, fontsize=7.5,
          loc="lower center", bbox_to_anchor=(0.5, 1.0))
panel_letter(ax, "b", dx=-0.12)

ax = fig.add_subplot(grid[1, 0])
order = load_m.abs().idxmax(axis=1).map(lambda c: int(c[2:])).sort_values(kind="stable").index
image = ax.imshow(load_m.loc[order].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_yticks(range(len(order)), order, fontsize=6.5)
ax.set_xticks(range(load_m.shape[1]),
              [f"{c}\n{v:.0f}%" for c, v in zip(load_m.columns, var_m["variance_%"])], fontsize=7)
ax.set_title("Standard morphometrics: loadings", fontsize=9)
fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
for s in ax.spines.values():
    s.set_visible(False)
panel_letter(ax, "c", dx=-0.3)

ax = fig.add_subplot(grid[1, 1])
image = ax.imshow(load_d.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
for i in range(load_d.shape[0]):
    for j in range(load_d.shape[1]):
        v = load_d.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 0.6 else "black")
ax.set_yticks(range(len(load_d)), [NAMES[d] for d in load_d.index], fontsize=8)
ax.set_xticks(range(load_d.shape[1]),
              [f"{c}\n{v:.0f}%" for c, v in zip(load_d.columns, var_d["share_of_positive_inertia_%"])],
              fontsize=7.5)
ax.set_title("Topological descriptors: correlation of each\nprincipal coordinate with each descriptor", fontsize=9)
fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
for s in ax.spines.values():
    s.set_visible(False)
panel_letter(ax, "d", dx=-0.3)
fig.savefig(SRC / "principal_axes.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("written", SRC / "area_comparison.png", SRC / "principal_axes.png")
