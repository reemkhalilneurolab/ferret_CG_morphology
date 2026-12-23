"""Sensitivity of the clustering to omitting each descriptor.

The square distance matrix is converted with ``squareform`` before scipy's
``linkage`` is called; otherwise scipy would treat each row as an observation
vector in 117-dimensional Euclidean space.

Each descriptor distance matrix is rescaled to unit mean before the
detection-weighted sum, as in the pipeline (config.NORMALIZE_DESCRIPTOR_DISTANCES
= True) and in the manuscript.
"""
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from _common import (PICKLES, PLOTS, RUN, combine, load_classes,
                     load_detection_weights, load_matrices, ward_clusters)

OUT = PLOTS / "descriptor_sensitivity_corrected"
OUT.mkdir(parents=True, exist_ok=True)

matrices = load_matrices()
classes = load_classes()
weights = load_detection_weights()
names = list(matrices)
index = matrices[names[0]].index
labels = classes.loc[index, "class"].to_numpy()

# Verify the corrected pipeline reproduces the manuscript dendrogram.
published = (pd.read_csv(PICKLES / "combined_detection_cluster_assignments.csv")
             .set_index("neuron_name").loc[index, "dendrogram_cluster"].to_numpy())
SCHEME = "mean"   # unit-mean rescaling, as in the pipeline
primary = combine(matrices, names, SCHEME, weights)
check = adjusted_rand_score(published, ward_clusters(primary, 2))
print(f"Corrected linkage vs published dendrogram: ARI = {check:.4f}")
assert check == 1.0, "corrected pipeline must reproduce the published clusters"

scenarios = {
    "all_seven_primary": names,
    "drop_tortuosity": [n for n in names if n != "Tortuosity"],
    "drop_branching_pattern": [n for n in names if n != "Branching_Pattern"],
    "drop_wiring": [n for n in names if n != "Wiring"],
    "drop_flux": [n for n in names if n != "Flux"],
    "drop_leaf": [n for n in names if n != "Leaf"],
    "drop_spread": [n for n in names if n != "Spread"],
    "spread_only": ["Spread"],
    "representative_correlated_group_leaf": ["Tortuosity", "Wiring", "Leaf", "Spread"],
}

rows = []
for label, subset in scenarios.items():
    combined = combine(matrices, subset, SCHEME, weights)
    predicted = ward_clusters(combined, 2)
    combined.to_pickle(OUT / f"{label}_combined_matrix.pkl")
    rows.append({
        "scenario": label,
        "descriptors": ";".join(subset),
        "n_descriptors": len(subset),
        "ARI_vs_class": adjusted_rand_score(labels, predicted),
        "silhouette_vs_class": silhouette_score(combined.values, labels,
                                                metric="precomputed"),
        "agreement_with_primary_ARI": adjusted_rand_score(published, predicted),
    })

results = pd.DataFrame(rows)
results.to_csv(OUT / "descriptor_sensitivity_results_corrected.csv", index=False)
print()
print(results.drop(columns="descriptors").to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

(OUT / "README.txt").write_text(
    "Descriptor-omission sensitivity recomputed with squareform-condensed Ward "
    "linkage on the detection-weighted sum of unit-mean-rescaled descriptor "
    "distance matrices, as in the pipeline. The all_seven_primary row reproduces "
    "the manuscript dendrogram exactly (ARI = 1.0).\n",
    encoding="utf-8")
