"""Morphological variance between and within the two cortical groups.

Is morphological variation greater between V1/V2 and extrastriate cortex or among
the extrastriate areas? The question matters for the comparison with Adusei et
al. (2021), who partitioned the variance among 50 extrastriate neurons only. The
present cohort pools 117 neurons from two groups, which adds a between-group
axis. If that component is large, the first split of the pooled dendrogram
captures it, and substructure within the extrastriate group appears at deeper
cuts.

This script quantifies the two components by distance-based PERMANOVA and shows
the substructure among the extrastriate neurons clustered on their own. Two
matrices are used; the values quoted in the paper are those of the matrix the
clustering uses (permanova_variance_partition_clustering_matrix.csv).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from _common import (PICKLES, PLOTS, combine, load_classes,
                     load_detection_weights, load_matrices, normalise,
                     ward_clusters)

OUT = PLOTS / "variance_partition"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(20260819)


def permanova(distance, labels, n_perm=4999):
    """Distance-based partition of sums of squares (Anderson 2001).

    Returns R2 = SS_between / SS_total and a permutation p-value for pseudo-F.
    """
    D = np.asarray(distance, dtype=float)
    n = len(D)
    sq = D ** 2
    ss_total = sq[np.triu_indices(n, 1)].sum() / n

    def ss_within(lab):
        total = 0.0
        for level in np.unique(lab):
            idx = np.flatnonzero(lab == level)
            if len(idx) < 2:
                continue
            block = sq[np.ix_(idx, idx)]
            total += block[np.triu_indices(len(idx), 1)].sum() / len(idx)
        return total

    labels = np.asarray(labels)
    groups = len(np.unique(labels))
    within = ss_within(labels)
    between = ss_total - within
    f_obs = (between / (groups - 1)) / (within / (n - groups))

    count = 1
    for _ in range(n_perm):
        permuted = RNG.permutation(labels)
        w = ss_within(permuted)
        f = ((ss_total - w) / (groups - 1)) / (w / (n - groups))
        if f >= f_obs:
            count += 1
    return between / ss_total, f_obs, count / (n_perm + 1)


matrices = load_matrices()
classes = load_classes()
names = list(matrices)
index = matrices[names[0]].index

combined = None
for name in names:
    term = normalise(matrices[name], "none")
    combined = term if combined is None else combined + term
combined = pd.DataFrame(combined, index=index, columns=index)

tier = classes.loc[index, "class"].to_numpy()
area = classes.loc[index, "area"].to_numpy()

rows = []

# 1. Between-tier variance, all 117 neurons.
r2, f, p = permanova(combined, tier)
rows.append({"contrast": "between tier (V1/V2 vs extrastriate)", "n": len(index),
             "groups": 2, "R2": r2, "pseudo_F": f, "p_perm": p})

# 2. Among-area variance within the extrastriate tier only, exactly the
#    population Adusei et al. analysed.
extra = index[tier == "PMLS-PLLS"]
r2e, fe, pe = permanova(combined.loc[extra, extra], area[tier == "PMLS-PLLS"])
rows.append({"contrast": "among areas within extrastriate (PMLS/PLLS/21A)",
             "n": len(extra), "groups": 3, "R2": r2e, "pseudo_F": fe, "p_perm": pe})

# 3. Among-area variance within V1/V2 is not testable: all 67 filenames carry
#    the same area label, so V1 and V2 cannot be separated from the archive.

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "permanova_variance_partition.csv", index=False)
print("Distance-based variance partition on the combined descriptor distance")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nBetween-tier variance is {r2 / r2e:.1f}x the among-area variance "
      f"within the extrastriate tier.")

# ---------------------------------------------------------------- substructure
# Does within-extrastriate substructure survive in the present representation
# once the between-tier axis is removed?
print("\nWithin-extrastriate substructure, 50 neurons clustered on their own")
sub = combined.loc[extra, extra]
area_extra = pd.Series(area[tier == "PMLS-PLLS"], index=extra)
for k in (2, 3, 4, 5, 6):
    labels_k = ward_clusters(sub, k)
    table = pd.crosstab(pd.Series(labels_k, index=extra, name=f"cluster_k{k}"),
                        area_extra.rename("area"))
    if k == 6:
        table.to_csv(OUT / "within_extrastriate_six_cluster_by_area.csv")
        print(f"\nk=6 (the Adusei cut), present descriptors:")
        print(table.to_string())

# Where do the 50 extrastriate neurons sit in the pooled dendrogram?
pooled = pd.Series(ward_clusters(combined, 2), index=index)
print("\nPooled k=2 assignment of the same 50 extrastriate neurons:")
print(pd.crosstab(pooled.loc[extra].rename("pooled_cluster"),
                  area_extra.rename("area")).to_string())

# ------------------------------------------------- the clustering matrix itself
# Everything above uses the plain sum of the raw descriptor distance matrices,
# in which Energy and Spread supply about 97% of the distance. The clustering
# reported in the paper uses a different matrix: each descriptor matrix is
# rescaled to unit mean and the detection-weighted sum is taken
# (pickles/combined_detection_weighted_matrix.pkl). The same two contrasts on
# that matrix are reported here and written to a separate file, so the two can
# be compared directly. A separate generator keeps the permutations above, and
# therefore the values in permanova_variance_partition.csv, unchanged.
RNG = np.random.default_rng(20260819)
clustering_matrix = combine(matrices, names, "mean", load_detection_weights())
stored = pd.read_pickle(PICKLES / "combined_detection_weighted_matrix.pkl")
assert np.allclose(clustering_matrix.values,
                   stored.loc[index, index].values, rtol=1e-8), \
    "recomputed combined matrix does not match the stored pipeline output"

r2c, fc, pc = permanova(clustering_matrix, tier)
r2ce, fce, pce = permanova(clustering_matrix.loc[extra, extra],
                           area[tier == "PMLS-PLLS"])
on_clustering_matrix = pd.DataFrame([
    {"contrast": "between tier (V1/V2 vs extrastriate)", "n": len(index),
     "groups": 2, "R2": r2c, "pseudo_F": fc, "p_perm": pc},
    {"contrast": "among areas within extrastriate (PMLS/PLLS/21A)",
     "n": len(extra), "groups": 3, "R2": r2ce, "pseudo_F": fce, "p_perm": pce},
])
on_clustering_matrix.to_csv(
    OUT / "permanova_variance_partition_clustering_matrix.csv", index=False)
print("\nSame two contrasts on the detection-weighted sum of unit-mean-rescaled")
print("descriptor matrices (the matrix the clustering uses):")
print(on_clustering_matrix.to_string(index=False,
                                     float_format=lambda v: f"{v:.4f}"))
print(f"\nBetween-tier variance is {r2c / r2ce:.1f}x the among-area variance "
      f"on this matrix.")
sizes = np.bincount(ward_clusters(clustering_matrix.loc[extra, extra], 6))[1:]
print("Cluster sizes of the 50 extrastriate neurons at k=6 on this matrix: "
      f"{sorted(sizes.tolist(), reverse=True)}")

agreement = adjusted_rand_score(ward_clusters(sub, 6), pooled.loc[extra])
print(f"\nARI between the within-tier six-cluster solution and the pooled "
      f"two-cluster assignment: {agreement:.4f}")
print("A low value is the expected result: the two analyses partition different "
      "variance and answer different questions.")
