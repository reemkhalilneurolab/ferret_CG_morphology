"""Area-level analyses: V1/V2, PMLS, PLLS and area 21a as four separate groups.

The main analysis compares V1/V2 with the three extrastriate areas pooled. This
script asks the questions that pooling cannot answer:

  1. Do PMLS, PLLS and area 21a differ from one another, on the combined
     descriptor distance and on each descriptor separately?
  2. Does each extrastriate area differ from V1/V2 when taken on its own?
  3. Is a difference one of location or of dispersion?
  4. Can a cross-validated discriminant analysis tell the areas apart, from the
     seven descriptors and from the standard morphometric variables?
  5. Does the area composition of the clusters differ?
  6. How many principal axes carry 80% of the variance, what loads on them, and
     do the areas separate on any of them?
  7. The conventional control: do the standard morphometric variables,
     analysed by PCA and by univariate tests, separate the areas?

Everything is written to plots/area_level/ as CSV. All random procedures use a
fixed seed, so the output is reproducible.
"""
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from _common import (PLOTS, REPO, RUN, combine, load_classes,
                     load_detection_weights, load_matrices, ward_clusters)
from analysis.lmeasure_analysis import to_per_object

warnings.filterwarnings("ignore")
OUT = PLOTS / "area_level"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261220
N_PERM = 9999
GROUPS = ["V1/V2", "PMLS", "PLLS", "21a"]
AREAS = ["PMLS", "PLLS", "21a"]
DESCRIPTORS = ["Tortuosity", "Branching_Pattern", "Wiring", "Flux", "Leaf",
               "Spread", "Energy"]
summary = {}


# ------------------------------------------------------------------ statistics
def bh(p):
    return multipletests(np.asarray(p, dtype=float), method="fdr_bh")[1]


def _ss_within(sq, labels):
    total = 0.0
    for level in np.unique(labels):
        idx = np.flatnonzero(labels == level)
        total += sq[np.ix_(idx, idx)].sum() / (2.0 * len(idx))
    return total


def permanova(distance, labels, rng, n_perm=N_PERM):
    """R2, pseudo-F and permutation p (Anderson 2001)."""
    sq = np.asarray(distance, dtype=float) ** 2
    labels = np.asarray(labels)
    n, g = len(labels), len(np.unique(labels))
    ss_total = sq.sum() / (2.0 * n)
    within = _ss_within(sq, labels)
    f_obs = ((ss_total - within) / (g - 1)) / (within / (n - g))
    count = 1
    for _ in range(n_perm):
        w = _ss_within(sq, rng.permutation(labels))
        if ((ss_total - w) / (g - 1)) / (w / (n - g)) >= f_obs:
            count += 1
    return (ss_total - within) / ss_total, f_obs, count / (n_perm + 1)


def centroid_distances(distance, labels):
    """Distance of every neuron to the centroid of its own group.

    Computed from the distance matrix alone. For a non-Euclidean distance the
    squared value can be slightly negative; the absolute value is taken before
    the square root, as in PERMDISP (Anderson 2006).
    """
    sq = np.asarray(distance, dtype=float) ** 2
    labels = np.asarray(labels)
    z = np.empty(len(labels))
    for level in np.unique(labels):
        idx = np.flatnonzero(labels == level)
        block = sq[np.ix_(idx, idx)]
        z[idx] = np.sqrt(np.abs(block.mean(axis=1) - block.sum() / (2 * len(idx) ** 2)))
    return z


def permdisp(distance, labels, rng, n_perm=N_PERM):
    """Test of equal multivariate dispersion: ANOVA F on distances to centroid."""
    labels = np.asarray(labels)
    z = centroid_distances(distance, labels)

    def f_stat(lab):
        levels = np.unique(lab)
        grand = z.mean()
        between = sum((lab == l).sum() * (z[lab == l].mean() - grand) ** 2 for l in levels)
        within = sum(((z[lab == l] - z[lab == l].mean()) ** 2).sum() for l in levels)
        return (between / (len(levels) - 1)) / (within / (len(z) - len(levels)))

    f_obs = f_stat(labels)
    count = 1 + sum(f_stat(rng.permutation(labels)) >= f_obs for _ in range(n_perm))
    means = {str(l): float(z[labels == l].mean()) for l in np.unique(labels)}
    return f_obs, count / (n_perm + 1), means


def monte_carlo_table_test(row_labels, col_labels, rng, n_perm=N_PERM):
    """Permutation test of independence in an r x c table (chi-square statistic)."""
    row_labels, col_labels = np.asarray(row_labels), np.asarray(col_labels)

    def chi2(cols):
        table = pd.crosstab(row_labels, cols).to_numpy(dtype=float)
        expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
        return ((table - expected) ** 2 / expected).sum()

    obs = chi2(col_labels)
    count = 1 + sum(chi2(rng.permutation(col_labels)) >= obs - 1e-12 for _ in range(n_perm))
    return count / (n_perm + 1)


def cv_predict(make_model, X, y, cv, precomputed=False):
    """Out-of-fold predictions for every repeat; returns list of (truth, pred)."""
    out = []
    for train, test in cv.split(np.zeros(len(y)), y):
        model = make_model()
        if precomputed:
            model.fit(X[np.ix_(train, train)], y[train])
            pred = model.predict(X[np.ix_(test, train)])
        else:
            model.fit(X[train], y[train])
            pred = model.predict(X[test])
        out.append((y[test], pred))
    return out


def cv_balanced_accuracy(make_model, X, y, seed, precomputed=False, repeats=10):
    """Mean balanced accuracy over repeated stratified 5-fold cross-validation.

    Balanced accuracy is computed once per repeat, on the pooled out-of-fold
    predictions of that repeat, so every neuron counts once per repeat.
    """
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    folds = cv_predict(make_model, X, y, cv, precomputed)
    scores, truths, preds = [], [], []
    for r in range(repeats):
        t = np.concatenate([f[0] for f in folds[r * 5:(r + 1) * 5]])
        p = np.concatenate([f[1] for f in folds[r * 5:(r + 1) * 5]])
        scores.append(balanced_accuracy_score(t, p))
        truths.append(t)
        preds.append(p)
    return float(np.mean(scores)), np.concatenate(truths), np.concatenate(preds)


def classification_test(make_model, X, y, labels_order, rng, precomputed=False,
                        n_perm=999):
    """Cross-validated balanced accuracy with a label-permutation p-value."""
    observed, truth, pred = cv_balanced_accuracy(make_model, X, y, SEED, precomputed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = cv_balanced_accuracy(make_model, X, rng.permutation(y), SEED,
                                       precomputed, repeats=2)[0]
    p = (1 + (null >= observed).sum()) / (n_perm + 1)
    table = confusion_matrix(truth, pred, labels=labels_order, normalize="true")
    return observed, p, float(np.mean(null)), pd.DataFrame(
        table, index=labels_order, columns=labels_order)


# ------------------------------------------------------------------------ data
matrices = load_matrices()
classes = load_classes()
index = matrices[DESCRIPTORS[0]].index
classes = classes.loc[index]
tier = np.where(classes["class"].to_numpy() == "V1-V2", "V1/V2", "extrastriate")
group = classes["area"].replace({"Unknown": "V1/V2", "21A": "21a"}).to_numpy()
assert sorted(pd.Series(group).value_counts().to_dict().items()) == sorted(
    {"V1/V2": 67, "PMLS": 20, "PLLS": 20, "21a": 10}.items())
extra = group != "V1/V2"

# The clustering matrix: detection-weighted sum of unit-mean-rescaled matrices.
D_w = combine(matrices, DESCRIPTORS, "mean", load_detection_weights()).to_numpy()
# Equal weights. The detection weights are derived from the two tier labels, so
# the equal-weight matrix is the one that owes nothing to any grouping.
D_eq = combine(matrices, DESCRIPTORS, "mean", None).to_numpy()

with open(RUN / "all_descriptors.pkl", "rb") as fh:
    step_functions = pickle.load(fh)
medians = pd.DataFrame({
    d: {n: np.median([v for _, v in step_functions[d][n] if v != 0]) for n in index}
    for d in DESCRIPTORS}).loc[index]
medians.to_csv(OUT / "per_neuron_descriptor_medians.csv")

raw = pd.read_csv(REPO / "data" / "Briggs" / "lmeasure_data.csv")
raw.columns = [c.strip() for c in raw.columns]
raw["neuron_name"] = (raw["Filename"].astype(str)
                      .str.replace(".swc", "", regex=False)
                      .str.replace(".CNG", "", regex=False)
                      .str.replace(" ", "_", regex=False)
                      .str.replace(".", "_", regex=False)
                      .str.replace("-", "_", regex=False))
raw = raw[raw["neuron_name"].isin(index)].drop_duplicates("neuron_name")
raw = raw.set_index("neuron_name").loc[index]
morph = to_per_object(raw.select_dtypes(include=[np.number]))
assert morph.shape == (117, 40) and not morph.isna().any().any()
Z_morph = StandardScaler().fit_transform(morph)
D_morph = squareform(pdist(Z_morph))

# ------------------------------------------- 1-3. PERMANOVA, pairwise, dispersion
rng = np.random.default_rng(SEED)
rows = []
for label, D in (("descriptors, detection-weighted", D_w),
                 ("descriptors, equal weights", D_eq),
                 ("standard morphometrics (40 variables)", D_morph)):
    for contrast, mask, lab in (
            ("V1/V2 vs pooled extrastriate", np.ones(117, bool), tier),
            ("four groups (V1/V2, PMLS, PLLS, 21a)", np.ones(117, bool), group),
            ("three extrastriate areas", extra, group)):
        sub = D[np.ix_(mask, mask)]
        r2, f, p = permanova(sub, lab[mask], rng)
        f_d, p_d, _ = permdisp(sub, lab[mask], rng)
        rows.append({"representation": label, "contrast": contrast,
                     "n": int(mask.sum()), "R2": r2, "pseudo_F": f, "p": p,
                     "dispersion_F": f_d, "dispersion_p": p_d})
omnibus = pd.DataFrame(rows)
omnibus.to_csv(OUT / "permanova_omnibus.csv", index=False)
print("PERMANOVA and dispersion, omnibus\n" + omnibus.to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

rows = []
for label, D in (("descriptors, detection-weighted", D_w),
                 ("standard morphometrics (40 variables)", D_morph)):
    block = []
    for i, a in enumerate(GROUPS):
        for b in GROUPS[i + 1:]:
            mask = (group == a) | (group == b)
            sub = D[np.ix_(mask, mask)]
            r2, f, p = permanova(sub, group[mask], rng)
            f_d, p_d, _ = permdisp(sub, group[mask], rng)
            block.append({"representation": label, "pair": f"{a} vs {b}",
                          "n": int(mask.sum()), "R2": r2, "pseudo_F": f, "p": p,
                          "dispersion_p": p_d})
    block = pd.DataFrame(block)
    block["p_BH"] = bh(block["p"])
    block["dispersion_p_BH"] = bh(block["dispersion_p"])
    rows.append(block)
pairwise = pd.concat(rows, ignore_index=True)
pairwise.to_csv(OUT / "permanova_pairwise.csv", index=False)
print("\nPairwise PERMANOVA\n" + pairwise.to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

z = centroid_distances(D_w, group)
dispersion = pd.DataFrame({
    "group": GROUPS,
    "n": [int((group == g).sum()) for g in GROUPS],
    "mean_distance_to_centroid": [z[group == g].mean() for g in GROUPS],
    "median_distance_to_centroid": [np.median(z[group == g]) for g in GROUPS]})
dispersion.to_csv(OUT / "dispersion_by_group.csv", index=False)
print("\nDispersion, detection-weighted descriptor distance\n" + dispersion.to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

# ----------------------------------------------- per descriptor, among the areas
rows = []
for d in DESCRIPTORS:
    D = matrices[d].to_numpy()
    r2_3, f_3, p_3 = permanova(D[np.ix_(extra, extra)], group[extra], rng)
    _, pd_3, _ = permdisp(D[np.ix_(extra, extra)], group[extra], rng)
    r2_4, f_4, p_4 = permanova(D, group, rng)
    kw3 = kruskal(*[medians.loc[group == a, d] for a in AREAS])
    rows.append({"descriptor": d,
                 "three_areas_R2": r2_3, "three_areas_F": f_3, "three_areas_p": p_3,
                 "three_areas_dispersion_p": pd_3,
                 "four_groups_R2": r2_4, "four_groups_F": f_4, "four_groups_p": p_4,
                 "three_areas_KW_H_on_medians": kw3.statistic,
                 "three_areas_KW_p_on_medians": kw3.pvalue,
                 **{f"median_{g}": medians.loc[group == g, d].median() for g in GROUPS}})
per_descriptor = pd.DataFrame(rows)
for col in ("three_areas_p", "four_groups_p", "three_areas_KW_p_on_medians",
            "three_areas_dispersion_p"):
    per_descriptor[col + "_BH"] = bh(per_descriptor[col])
per_descriptor.to_csv(OUT / "per_descriptor_area_tests.csv", index=False)
print("\nPer descriptor\n" + per_descriptor[[
    "descriptor", "three_areas_R2", "three_areas_p", "three_areas_p_BH",
    "three_areas_dispersion_p", "three_areas_KW_p_on_medians_BH",
    "four_groups_R2", "four_groups_p_BH"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

# Follow-up for any descriptor with an among-area effect after correction.
rows = []
for d in per_descriptor.loc[per_descriptor["three_areas_p_BH"] < 0.05, "descriptor"]:
    D = matrices[d].to_numpy()
    block = []
    for i, a in enumerate(AREAS):
        for b in AREAS[i + 1:]:
            mask = (group == a) | (group == b)
            r2, f, p = permanova(D[np.ix_(mask, mask)], group[mask], rng)
            _, p_d, _ = permdisp(D[np.ix_(mask, mask)], group[mask], rng)
            block.append({"descriptor": d, "pair": f"{a} vs {b}", "R2": r2,
                          "pseudo_F": f, "p": p, "dispersion_p": p_d})
    block = pd.DataFrame(block)
    block["p_BH"] = bh(block["p"])
    # Leave-one-neuron-out: is the omnibus result carried by a single neuron?
    idx = np.flatnonzero(extra)
    loo = [permanova(D[np.ix_(np.delete(idx, k), np.delete(idx, k))],
                     group[np.delete(idx, k)], rng, n_perm=1999)[2]
           for k in range(len(idx))]
    block["omnibus_leave_one_out_p_min"] = min(loo)
    block["omnibus_leave_one_out_p_max"] = max(loo)
    rows.append(block)
if rows:
    followup = pd.concat(rows, ignore_index=True)
    followup.to_csv(OUT / "per_descriptor_pairwise_followup.csv", index=False)
    print("\nPairwise follow-up\n" + followup.to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))

# ------------------------------------------- each extrastriate area against V1/V2
rows = []
for a in AREAS:
    for d in DESCRIPTORS:
        x, y = medians.loc[group == "V1/V2", d], medians.loc[group == a, d]
        u, p = mannwhitneyu(x, y, alternative="two-sided")
        rows.append({"area": a, "descriptor": d, "median_V1V2": x.median(),
                     "median_area": y.median(),
                     "rank_biserial_r": 2 * u / (len(x) * len(y)) - 1, "p": p})
area_vs_v1 = pd.DataFrame(rows)
area_vs_v1["p_BH"] = bh(area_vs_v1["p"])
area_vs_v1.to_csv(OUT / "each_area_vs_V1V2_descriptor_medians.csv", index=False)
print("\nEach area against V1/V2 (BH across 21 tests): significant tests per area")
print(area_vs_v1.assign(sig=area_vs_v1["p_BH"] < 0.05).groupby("area")["sig"].sum().to_string())

# Tier comparison on per-neuron medians (Table 2 of the paper).
rows = []
for d in DESCRIPTORS:
    x, y = medians.loc[group == "V1/V2", d], medians.loc[extra, d]
    u, p = mannwhitneyu(x, y, alternative="two-sided")
    rows.append({"descriptor": d, "median_V1V2": x.median(),
                 "median_extrastriate": y.median(),
                 "rank_biserial_r": 2 * u / (len(x) * len(y)) - 1, "p": p})
tier_table = pd.DataFrame(rows)
tier_table["p_BH"] = bh(tier_table["p"])
tier_table.to_csv(OUT / "tier_descriptor_medians_table2.csv", index=False)

# ---------------------------------------------------------- 4. discriminant analysis
X_desc = np.log(medians.to_numpy())          # medians are positive and right-skewed


def lda():
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def knn():
    return KNeighborsClassifier(n_neighbors=5, metric="precomputed")


rows, confusions = [], {}
tasks = (("two tiers", np.ones(117, bool), tier, ["V1/V2", "extrastriate"]),
         ("four groups", np.ones(117, bool), group, GROUPS),
         ("three extrastriate areas", extra, group, AREAS))
for task, mask, lab, order in tasks:
    y = lab[mask]
    for name, model, X, pre in (
            ("descriptors: LDA on 7 per-neuron medians", lda, X_desc[mask], False),
            ("descriptors: 5-nearest-neighbour on the combined distance", knn,
             D_w[np.ix_(mask, mask)], True),
            ("morphometrics: LDA on 40 variables", lda, Z_morph[mask], False)):
        acc, p, null_mean, table = classification_test(model, X, y, order, rng, pre)
        rows.append({"task": task, "classifier": name, "n": int(mask.sum()),
                     "chance": 1 / len(order), "balanced_accuracy": acc,
                     "permutation_null_mean": null_mean, "p": p})
        confusions[f"{task} | {name}"] = table
        table.to_csv(OUT / ("confusion_" + task.replace(" ", "_") + "_" +
                            name.split(":")[0] + "_" +
                            ("knn" if pre else "lda") + ".csv"))
classification = pd.DataFrame(rows)
classification.to_csv(OUT / "discriminant_cross_validated.csv", index=False)
print("\nCross-validated discriminant analysis\n" + classification.to_string(
    index=False, float_format=lambda v: f"{v:.3f}"))
for key in ("four groups | descriptors: LDA on 7 per-neuron medians",
            "three extrastriate areas | descriptors: LDA on 7 per-neuron medians"):
    print(f"\nConfusion (rows = true area, proportions), {key}\n"
          + confusions[key].to_string(float_format=lambda v: f"{v:.2f}"))

# Standardised discriminant coefficients, fitted on all neurons of the task.
rows = []
for task, mask, lab, order in tasks[1:]:
    Xs = StandardScaler().fit_transform(X_desc[mask])
    model = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xs, lab[mask])
    ratio = model.explained_variance_ratio_
    for k in range(min(2, model.scalings_.shape[1])):
        coef = model.scalings_[:, k]
        for d, c in zip(DESCRIPTORS, coef / np.abs(coef).max()):
            rows.append({"task": task, "function": f"LD{k + 1}",
                         "share_of_between_group_variance": ratio[k],
                         "descriptor": d, "standardised_coefficient": c})
coefficients = pd.DataFrame(rows)
coefficients.to_csv(OUT / "discriminant_coefficients.csv", index=False)

# ------------------------------------------------------- 5. cluster composition
rows, tables = [], {}
for label, D in (("descriptors", D_w), ("morphometrics", D_morph)):
    for scope, mask in (("all 117 neurons", np.ones(117, bool)),
                        ("50 extrastriate neurons alone", extra)):
        sub = D[np.ix_(mask, mask)]
        for k in (2, 3, 4, 5, 6):
            cl = ward_clusters(sub, k)
            g = group[mask]
            keep = g != "V1/V2"
            p = monte_carlo_table_test(g[keep], cl[keep], rng)
            sizes = np.bincount(cl)[1:]
            rows.append({"representation": label, "scope": scope, "k": k,
                         "cluster_sizes": " ".join(map(str, sorted(sizes, reverse=True))),
                         "single_neuron_clusters": int((sizes == 1).sum()),
                         "area_by_cluster_p_extrastriate": p})
            tables[(label, scope, k)] = pd.crosstab(
                pd.Series(g, name="area"), pd.Series(cl, name="cluster")).reindex(
                    [x for x in GROUPS if x in set(g)])
composition = pd.DataFrame(rows)
composition.to_csv(OUT / "cluster_composition_tests.csv", index=False)
for (label, scope, k), table in tables.items():
    if k in (2, 6):
        table.to_csv(OUT / f"composition_{label}_{'all' if 'all' in scope else 'extrastriate'}_k{k}.csv")
print("\nCluster composition by area\n" + composition.to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

# -------------------------------------------- 6-7. principal axes and loadings
# (a) Standard morphometrics: ordinary PCA of the 40 standardised variables.
values, vectors = np.linalg.eigh(np.cov(Z_morph, rowvar=False))
order = np.argsort(values)[::-1]
values, vectors = values[order], vectors[:, order]
share = values / values.sum()
n_morph = int(np.searchsorted(np.cumsum(share), 0.80) + 1)
scores_m = Z_morph @ vectors
loadings_m = pd.DataFrame(vectors[:, :n_morph] * np.sqrt(values[:n_morph]),
                          index=morph.columns,
                          columns=[f"PC{i + 1}" for i in range(n_morph)])
loadings_m.to_csv(OUT / "morphometric_pca_loadings.csv")

# (b) Descriptors: principal-coordinate analysis of the combined distance.
n = len(D_w)
J = np.eye(n) - 1.0 / n
ev, evec = np.linalg.eigh(-0.5 * J @ (D_w ** 2) @ J)
order = np.argsort(ev)[::-1]
ev, evec = ev[order], evec[:, order]
positive = ev[ev > 1e-9]
share_d = positive / positive.sum()
n_desc = int(np.searchsorted(np.cumsum(share_d), 0.80) + 1)
scores_d = evec[:, :n_desc] * np.sqrt(ev[:n_desc])
# A principal-coordinate analysis has no variable loadings. The closest
# equivalent is the correlation of each axis with each descriptor's per-neuron
# median, reported here.
loadings_d = pd.DataFrame(
    [[spearmanr(scores_d[:, k], medians[d]).statistic for k in range(n_desc)]
     for d in DESCRIPTORS],
    index=DESCRIPTORS, columns=[f"PCo{i + 1}" for i in range(n_desc)])
loadings_d.to_csv(OUT / "descriptor_pcoa_axis_correlations.csv")

rows = []
for label, scores, shares, count, prefix in (
        ("morphometrics", scores_m, share, n_morph, "PC"),
        ("descriptors", scores_d, share_d, n_desc, "PCo")):
    block = []
    for k in range(count):
        s = scores[:, k]
        u, p_t = mannwhitneyu(s[group == "V1/V2"], s[extra])
        block.append({"representation": label, "axis": f"{prefix}{k + 1}",
                      "variance_%": 100 * shares[k],
                      "cumulative_%": 100 * np.cumsum(shares)[k],
                      "tier_p": p_t,
                      "tier_rank_biserial_r": 2 * u / (67 * 50) - 1,
                      "three_areas_KW_p": kruskal(*[s[group == a] for a in AREAS]).pvalue,
                      "four_groups_KW_p": kruskal(*[s[group == g] for g in GROUPS]).pvalue})
    block = pd.DataFrame(block)
    for col in ("tier_p", "three_areas_KW_p", "four_groups_KW_p"):
        block[col + "_BH"] = bh(block[col])
    rows.append(block)
axes = pd.concat(rows, ignore_index=True)
axes.to_csv(OUT / "principal_axes_area_tests.csv", index=False)
print("\nPrincipal axes\n" + axes.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

rows = []
for label, scores, count in (("morphometrics", scores_m, n_morph),
                             ("descriptors", scores_d, n_desc)):
    E = squareform(pdist(scores[:, :count]))
    for contrast, mask, lab in (
            ("V1/V2 vs pooled extrastriate", np.ones(117, bool), tier),
            ("four groups", np.ones(117, bool), group),
            ("three extrastriate areas", extra, group)):
        r2, f, p = permanova(E[np.ix_(mask, mask)], lab[mask], rng)
        rows.append({"representation": label, "axes_retained": count,
                     "contrast": contrast, "R2": r2, "pseudo_F": f, "p": p})
retained = pd.DataFrame(rows)
retained.to_csv(OUT / "permanova_on_retained_axes.csv", index=False)
print("\nPERMANOVA on the retained axes\n" + retained.to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))

pd.DataFrame({"component": np.arange(1, 41), "variance_%": 100 * share,
              "cumulative_%": 100 * np.cumsum(share)}).to_csv(
                  OUT / "morphometric_pca_variance.csv", index=False)
pd.DataFrame({"axis": np.arange(1, len(share_d) + 1), "share_of_positive_inertia_%": 100 * share_d,
              "cumulative_%": 100 * np.cumsum(share_d)}).to_csv(
                  OUT / "descriptor_pcoa_variance.csv", index=False)

# ------------------------------- 7. univariate tests on the morphometric variables
rows = []
for v in morph.columns:
    rows.append({"variable": v,
                 **{f"median_{g}": morph.loc[group == g, v].median() for g in GROUPS},
                 "three_areas_KW_p": kruskal(*[morph.loc[group == a, v] for a in AREAS]).pvalue,
                 "four_groups_KW_p": kruskal(*[morph.loc[group == g, v] for g in GROUPS]).pvalue,
                 "tier_p": mannwhitneyu(morph.loc[group == "V1/V2", v], morph.loc[extra, v]).pvalue})
univariate = pd.DataFrame(rows)
for col in ("three_areas_KW_p", "four_groups_KW_p", "tier_p"):
    univariate[col + "_BH"] = bh(univariate[col])
univariate.to_csv(OUT / "morphometric_univariate_area_tests.csv", index=False)

summary.update({
    "morphometric_PCs_for_80pct": n_morph,
    "morphometric_PC1_PC2_%": [round(100 * share[0], 1), round(100 * share[1], 1)],
    "descriptor_PCoA_axes_for_80pct_of_positive_inertia": n_desc,
    "descriptor_PCoA_axis1_axis2_%": [round(100 * share_d[0], 1), round(100 * share_d[1], 1)],
    "descriptor_PCoA_negative_eigenvalues": int((ev < -1e-9).sum()),
    "descriptor_PCoA_negative_inertia_as_%_of_positive": round(
        100 * abs(ev[ev < -1e-9].sum()) / positive.sum(), 1),
    "morphometric_variables_differing_among_three_areas_BH": int(
        (univariate["three_areas_KW_p_BH"] < 0.05).sum()),
    "morphometric_variables_differing_between_tiers_BH": int(
        (univariate["tier_p_BH"] < 0.05).sum()),
    "morphometric_axes_differing_among_three_areas_BH": int(
        ((axes["representation"] == "morphometrics") & (axes["three_areas_KW_p_BH"] < 0.05)).sum()),
    "descriptor_axes_differing_among_three_areas_BH": int(
        ((axes["representation"] == "descriptors") & (axes["three_areas_KW_p_BH"] < 0.05)).sum()),
})
(OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("\n" + json.dumps(summary, indent=2))
