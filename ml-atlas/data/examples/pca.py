# PCA: пошук напрямків, уздовж яких дані змінюються найбільше
import numpy as np
from sklearn.decomposition import PCA

rng = np.random.default_rng(7)
angle = np.deg2rad(35)
rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
X = rng.normal(0, [1.0, 0.25], size=(200, 2)) @ rotation.T  # витягнута хмара під кутом

pca = PCA(n_components=2).fit(X)
print("Частка поясненої дисперсії:", pca.explained_variance_ratio_.round(3))
print("Головні компоненти (рядки):\n", pca.components_.round(2))

X_1d = PCA(n_components=1).fit_transform(X)  # проєкція 2D → 1D
print("Форма після стиснення:", X_1d.shape)
