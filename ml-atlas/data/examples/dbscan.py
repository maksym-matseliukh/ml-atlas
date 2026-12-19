# DBSCAN: кластери довільної форми та виявлення шуму
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=200, noise=0.1, random_state=7)

model = DBSCAN(eps=0.2, min_samples=5)  # eps — радіус сусідства, min_samples — поріг щільності
labels = model.fit_predict(X)

n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
print("Кластерів:", n_clusters)
print("Точок шуму (мітка -1):", int(np.sum(labels == -1)))
print("Ядрових точок:", len(model.core_sample_indices_))
