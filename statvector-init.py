import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# plug in NON-NEGATIVE SKILL stats (no negative differentials or neutral stats like time); ensure each index corresponds to the same test (e.g. same player or same game)
kills = np.array([16, 23, 17, 21, 18, 15, 14, 13, 17, 12, 16, 16, 24, 18, 16, 17, 19, 14, 22, 17])
assists = np.array([9, 6, 5, 4, 7, 10, 4, 4, 3, 6, 8, 9, 5, 7, 7, 7, 8, 5, 9, 6])
damage = np.array([2940, 3924, 2473, 3349, 2870, 2635, 2246, 2483, 2669, 2299, 2514, 2912, 3902, 3317, 2838, 3192, 3098, 2357, 4165, 2772])

stacked_stats = np.column_stack((kills, assists, damage))
if np.any(stacked_stats < 0): # test for positivity
    raise ValueError("All skill stats must be non-negative.")

scaler = StandardScaler().fit(stacked_stats)
scaled_stats = scaler.transform(stacked_stats)

pca = PCA().fit(scaled_stats)
keep = pca.explained_variance_ > 0.7
components = pca.components_[keep].copy()
eigenvalues = pca.explained_variance_[keep]

for i in range(components.shape[0]):
    if components[i, np.argmax(np.abs(components[i]))] < 0:
        components[i] *= -1

scaled_components = components * np.sqrt(eigenvalues)[:, np.newaxis]
zero_baseline = scaler.transform(np.zeros((1, stacked_stats.shape[1]))) @ scaled_components.T
proj_matrix = scaled_components.T / scaler.scale_[:, np.newaxis] # transform
proj_offset = ((-scaler.mean_ / scaler.scale_) @ scaled_components.T - zero_baseline).ravel()

hist_coords = np.maximum(stacked_stats @ proj_matrix + proj_offset, 0.0)
global_dim_mean = hist_coords.mean(axis=0)
global_dim_std = np.where(hist_coords.std(axis=0) == 0, 1.0, hist_coords.std(axis=0))
dim_importance = eigenvalues / eigenvalues.sum()

np.savez(
    "pca_elo_model.npz",
    proj_matrix=proj_matrix,
    proj_offset=proj_offset,
    global_dim_mean=global_dim_mean,
    global_dim_std=global_dim_std,
    dim_importance=dim_importance,
)
print("Saved pca_elo_model.npz")
