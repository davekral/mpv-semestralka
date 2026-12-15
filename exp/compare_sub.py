"""Agreement (ARI) between two submissions, per dataset: python exp/compare_sub.py a.csv b.csv"""
import sys
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
a, b = (pd.read_csv(f) for f in sys.argv[1:3])
m = pd.read_csv("data/metadata.csv")[["image_id", "dataset"]]
x = a.merge(b, on="image_id", suffixes=("_a", "_b")).merge(m, on="image_id")
for ds, g in x.groupby("dataset"):
    print(f"{ds:20s} ARI {ari(g.cluster_a, g.cluster_b):.3f}  clusters {g.cluster_a.nunique()} -> {g.cluster_b.nunique()}")
