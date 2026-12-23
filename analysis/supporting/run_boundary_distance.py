"""Distance of each neuron from the group boundary in the descriptor PCoA plane.

The descriptor panel of the clustering figure draws a logistic-regression
boundary between V1/V2 and the extrastriate neurons in the plane of the first
two principal coordinates. This script measures how far each neuron lies from
that line and asks whether the extrastriate neurons that cluster with V1/V2
sit nearer to it than the neurons whose cluster agrees with their group.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression

from _common import PICKLES, PLOTS, load_classes, ward_clusters

OUT = PLOTS / "area_level"
OUT.mkdir(parents=True, exist_ok=True)

classes = load_classes()
index = classes.index
combined = pd.read_pickle(PICKLES / "combined_detection_weighted_matrix.pkl").loc[index, index]
D = combined.to_numpy(dtype=float)
n = len(D)
J = np.eye(n) - 1.0 / n
values, vectors = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
order = np.argsort(values)[::-1]
coords = vectors[:, order[:2]] * np.sqrt(values[order[:2]])

is_v1 = (classes["class"] == "V1-V2").to_numpy()
model = LogisticRegression(max_iter=5000).fit(coords, classes["class"].to_numpy())
distance = np.abs(model.decision_function(coords)) / np.linalg.norm(model.coef_)

cluster = ward_clusters(D, 2)
v1_cluster = np.bincount(cluster[is_v1]).argmax()
crossed = (~is_v1) & (cluster == v1_cluster)        # extrastriate, in the V1/V2 cluster
agree = ~crossed
assert crossed.sum() == 19 and (is_v1 & (cluster != v1_cluster)).sum() == 0

u, p = mannwhitneyu(distance[crossed], distance[agree], alternative="two-sided")
quartile = np.quantile(distance, 0.25)
half = np.median(distance)
result = pd.DataFrame([{
    "n_crossed": int(crossed.sum()), "n_agree": int(agree.sum()),
    "median_distance_crossed": np.median(distance[crossed]),
    "median_distance_agree": np.median(distance[agree]),
    "mann_whitney_p": p,
    "crossed_in_lowest_quartile": int((distance[crossed] <= quartile).sum()),
    "crossed_below_overall_median": int((distance[crossed] <= half).sum()),
    "crossed_on_V1V2_side_of_boundary": int(
        (model.predict(coords[crossed]) == "V1-V2").sum()),
}])
result.to_csv(OUT / "boundary_distance.csv", index=False)
pd.DataFrame({"neuron": index, "distance_to_boundary": distance,
              "crossed": crossed}).to_csv(OUT / "boundary_distance_per_neuron.csv", index=False)
print(result.T.to_string(header=False))
