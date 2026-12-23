"""Compare the published variants of the Leaf and Spread descriptors.

Correcting Leaf and Spread to the definitions written in the manuscript lowered
their individual class separation sharply (Leaf ARI 0.450 -> 0.093, Spread
0.499 -> 0.239). Before deciding which definition the paper should use, this
compares every variant that has a published basis, so the choice rests on an
argument rather than on whichever scores best.

Leaf variants
  R      raw reachable-leaf count, the construction in Khalil et al. [25]
  R_over_L  reachable leaves / total leaves, the manuscript's stated definition
  L_over_R  the reciprocal, an earlier implementation

Spread variants
  apical  apical tree only, reported in the manuscript as a sensitivity check
  whole   whole dendritic tree, the definition used in the manuscript

A key question for interpretation: how much of each variant's class separation
comes from neuron size rather than shape? L/R and R both scale with the total
leaf count, and extrastriate cells have more leaves than V1/V2 cells, so those
variants can separate the classes partly by encoding size.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

# _common puts the repository root on sys.path, so it has to be imported before
# config and neurotopo when this script is run from the repository root.
from _common import RUN, load_classes, ward_clusters

import config
import neurotopo.descriptors as D
import neurotopo.utils as utl

OUT = RUN / "plots" / "descriptor_variants"
OUT.mkdir(parents=True, exist_ok=True)


def leaf_profile(neuron, mode):
    """Leaf step function under a given convention."""
    import networkx as nx
    graph = neuron["neuron_as_graph"]
    frame = neuron["swc_df"]
    radius_col = "euclidean_distance_to_soma"
    bifurcations = frame[frame["node_type"] == "bifurcation"][["ID", radius_col]]
    terminations = frame[frame["node_type"] == "termination"][["ID", radius_col]]
    leaf_ids = set(terminations["ID"])
    paths = [nx.shortest_path(graph, source=1, target=t) for t in leaf_ids]
    total = len(leaf_ids)

    values = [(0.0, {"R": float(total), "R_over_L": 1.0, "L_over_R": 1.0}[mode])]
    for _, row in pd.concat([bifurcations, terminations]).iterrows():
        node = row["ID"]
        reachable = 1 if node in leaf_ids else sum(1 for p in paths if node in p)
        if mode == "R":
            value = float(reachable)
        elif mode == "R_over_L":
            value = reachable / total
        else:
            value = total / reachable
        values.append((row[radius_col], value))
    values.sort(key=lambda t: t[0])
    return D.normalize_descriptor_radii(values)


def spread_profile(neuron, scope):
    """Spread step function over the apical tree or the whole dendritic tree.

    ``calculate_spread_descriptor`` measures the whole dendritic tree (soma,
    basal and apical nodes). The apical-only variant is obtained by removing
    the basal nodes before the call, so that the hull and the path length are
    taken over soma + apical nodes only. A reconstruction that carries no
    apical label has no apical-only Spread and returns None.
    """
    if scope == "apical":
        frame = neuron["swc_df"]
        if not (frame["Type"] == D.APICAL_TYPE).any():
            return None
        neuron = dict(neuron)
        neuron["swc_df"] = frame[frame["Type"] != D.BASAL_TYPE].copy()
    # Returns (spread_index, volume, path); only the index is the descriptor.
    return D.calculate_spread_descriptor(neuron)[0]


def distance_matrix(profiles, names):
    n = len(names)
    out = np.zeros((n, n))
    for i in range(n):
        xi = [r for r, _ in profiles[names[i]]]
        yi = [v for _, v in profiles[names[i]]]
        for j in range(i + 1, n):
            xj = [r for r, _ in profiles[names[j]]]
            yj = [v for _, v in profiles[names[j]]]
            d = utl.calculate_l1_difference((xi, yi), (xj, yj))
            out[i, j] = out[j, i] = d
    return pd.DataFrame(out, index=names, columns=names)


def main():
    config.PLOT_STEP_FUNCTION = False
    config.PLOT_NEURON = False
    from neurotopo.neuron_processor import process_swc_directory

    neurons, class_frame, _ = process_swc_directory()
    names = sorted(neurons)
    classes = class_frame.set_index("neuron_name").loc[names, "class"].to_numpy()
    leaf_totals = np.array([
        (neurons[n]["swc_df"]["node_type"] == "termination").sum() for n in names
    ], dtype=float)

    variants = {}
    for mode in ("R", "R_over_L", "L_over_R"):
        variants[f"Leaf[{mode}]"] = {n: leaf_profile(neurons[n], mode) for n in names}
    for scope in ("apical", "whole"):
        profiles = {n: spread_profile(neurons[n], scope) for n in names}
        # The apical-only variant is undefined for reconstructions without an
        # apical label; it is evaluated on the neurons that have one.
        variants[f"Spread[{scope}]"] = {n: p for n, p in profiles.items()
                                        if p is not None}

    class_of = dict(zip(names, classes))
    leaves_of = dict(zip(names, leaf_totals))
    rows = []
    for label, profiles in variants.items():
        members = [n for n in names if n in profiles]
        member_classes = np.array([class_of[n] for n in members])
        member_leaves = np.array([leaves_of[n] for n in members])
        matrix = distance_matrix(profiles, members)
        predicted = ward_clusters(matrix, 2)
        values = np.asarray(matrix, dtype=float)
        off = values[np.triu_indices(len(members), 1)]
        # How much of the geometry simply tracks neuron size?
        size_gap = np.abs(member_leaves[:, None] - member_leaves[None, :])
        size_corr = pd.Series(off).corr(
            pd.Series(size_gap[np.triu_indices(len(members), 1)]), method="spearman")
        rows.append({
            "variant": label,
            "n_neurons": len(members),
            "ARI": adjusted_rand_score(member_classes, predicted),
            "silhouette": silhouette_score(values, member_classes, metric="precomputed"),
            "mean_distance": off.mean(),
            "rho_with_leaf_count_difference": abs(size_corr),
        })
        matrix.to_pickle(OUT / f"{label.replace('[', '_').replace(']', '')}_matrix.pkl")

    result = pd.DataFrame(rows).sort_values("ARI", ascending=False)
    result.to_csv(OUT / "descriptor_variant_comparison.csv", index=False)
    print(f"cohort: {len(names)} neurons\n")
    print(result.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nrho_with_leaf_count_difference is the Spearman correlation between a")
    print("variant's pairwise distances and the absolute difference in leaf count.")
    print("A high value means the variant separates cells largely by size.")


if __name__ == "__main__":
    main()
