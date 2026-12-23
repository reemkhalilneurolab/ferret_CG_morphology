"""Morphometric sensitivity: a control on the area-level analysis.

Sixteen of the forty L-Measure variables are derived from the radius field,
which in these reconstructions records tracing presets rather than measured
diameters; three more (Width, Height, Depth) depend on how each file happens
to be oriented; Fragmentation depends on how densely the tracer sampled each
branch and Helix is close to constant. The area and group comparisons are
repeated without them, to check that a difference is not produced by tracing
conventions.

Output: plots/area_level/morphometric_sensitivity.csv
"""
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from _common import PLOTS, REPO, load_classes, load_matrices, ward_clusters
from analysis.lmeasure_analysis import to_per_object

warnings.filterwarnings("ignore")
OUT = PLOTS / "area_level"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261221
N_PERM = 9999
DESCRIPTORS = ["Tortuosity", "Branching_Pattern", "Wiring", "Flux", "Leaf",
               "Spread", "Energy"]
AREAS = ["PMLS", "PLLS", "21a"]
RADIUS_DERIVED = ["Diameter", "Diameter_pow", "SectionArea", "Surface", "Volume",
                  "Taper_1", "Taper_2", "Daughter_Ratio", "Parent_Daughter_Ratio",
                  "Pk", "Pk_2", "Pk_classic", "HillmanThreshold", "Diam_threshold",
                  "Last_parent_diam", "Soma_Surface"]
ORIENTATION_OR_SAMPLING = ["Width", "Height", "Depth", "Fragmentation", "Helix"]
rng = np.random.default_rng(SEED)


def _ss_within(sq, labels):
    total = 0.0
    for level in np.unique(labels):
        idx = np.flatnonzero(labels == level)
        total += sq[np.ix_(idx, idx)].sum() / (2.0 * len(idx))
    return total


def permanova(distance, labels, strata=None, n_perm=N_PERM):
    """R2, pseudo-F and permutation p; labels are shuffled within ``strata``."""
    sq = np.asarray(distance, dtype=float) ** 2
    labels = np.asarray(labels)
    n, g = len(labels), len(np.unique(labels))
    ss_total = sq.sum() / (2.0 * n)

    def f_of(lab):
        w = _ss_within(sq, lab)
        return ((ss_total - w) / (g - 1)) / (w / (n - g)), w

    f_obs, within = f_of(labels)
    groups = None if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    count = 1
    for _ in range(n_perm):
        if groups is None:
            shuffled = rng.permutation(labels)
        else:
            shuffled = labels.copy()
            for idx in groups:
                shuffled[idx] = labels[rng.permutation(idx)]
        if f_of(shuffled)[0] >= f_obs:
            count += 1
    return (ss_total - within) / ss_total, f_obs, count / (n_perm + 1)


def lda():
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def cv_accuracy(X, y, repeats=10, seed=SEED, return_predictions=False):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    predictions = np.empty((repeats, len(y)), dtype=object)
    for k, (train, test) in enumerate(cv.split(X, y)):
        predictions[k // 5, test] = lda().fit(X[train], y[train]).predict(X[test])
    score = float(np.mean([balanced_accuracy_score(y, row) for row in predictions]))
    return (score, predictions) if return_predictions else score


def cv_test(X, y, n_perm=999):
    observed = cv_accuracy(X, y)
    null = [cv_accuracy(X, rng.permutation(y), repeats=2) for _ in range(n_perm)]
    return observed, (1 + sum(v >= observed for v in null)) / (n_perm + 1)


# ------------------------------------------------------------------------ data
matrices = load_matrices()
classes = load_classes()
index = matrices[DESCRIPTORS[0]].index
classes = classes.loc[index]
group = classes["area"].replace({"Unknown": "V1/V2", "21A": "21a"}).to_numpy()
extra = group != "V1/V2"
tier = np.where(extra, "extrastriate", "V1/V2")


raw = pd.read_csv(REPO / "data" / "Briggs" / "lmeasure_data.csv")
raw.columns = [c.strip() for c in raw.columns]
raw["neuron_name"] = (raw["Filename"].astype(str)
                      .str.replace(".swc", "", regex=False)
                      .str.replace(".CNG", "", regex=False)
                      .str.replace(" ", "_", regex=False)
                      .str.replace(".", "_", regex=False)
                      .str.replace("-", "_", regex=False))
raw = raw[raw["neuron_name"].isin(index)].drop_duplicates("neuron_name")
morph = to_per_object(raw.set_index("neuron_name").loc[index].select_dtypes(include=[np.number]))
sets = {
    "all 40 variables": list(morph.columns),
    "24 variables not derived from the radius field":
        [c for c in morph.columns if c not in RADIUS_DERIVED],
    "19 variables, also without orientation- and sampling-dependent ones":
        [c for c in morph.columns if c not in RADIUS_DERIVED + ORIENTATION_OR_SAMPLING],
}
assert [len(v) for v in sets.values()] == [40, 24, 19]

# ------------------------------------------------------- morphometric sensitivity
rows = []
Z = {}
for name, columns in sets.items():
    Z[name] = StandardScaler().fit_transform(morph[columns])
    E = squareform(pdist(Z[name]))
    r2_t, f_t, p_t = permanova(E, tier)
    r2_a, f_a, p_a = permanova(E[np.ix_(extra, extra)], group[extra])
    acc_t, pa_t = cv_test(Z[name], tier)
    acc_a, pa_a = cv_test(Z[name][extra], group[extra])
    cl = ward_clusters(E, 2)
    v1_cluster = np.bincount(cl[~extra]).argmax()
    rows.append({"variable_set": name, "n_variables": len(columns),
                 "group_R2": r2_t, "group_F": f_t, "group_p": p_t,
                 "three_areas_R2": r2_a, "three_areas_F": f_a, "three_areas_p": p_a,
                 "group_LDA_balanced_accuracy": acc_t, "group_LDA_p": pa_t,
                 "three_areas_LDA_balanced_accuracy": acc_a, "three_areas_LDA_p": pa_a,
                 "extrastriate_in_V1V2_cluster": int((extra & (cl == v1_cluster)).sum()),
                 "V1V2_outside_V1V2_cluster": int((~extra & (cl != v1_cluster)).sum())})
sensitivity = pd.DataFrame(rows)
sensitivity.to_csv(OUT / "morphometric_sensitivity.csv", index=False)
print("Morphometric sensitivity\n" + sensitivity.T.to_string(header=False))
