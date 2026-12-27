import numpy as np
import torch

import joblib
from sklearn.decomposition import PCA

device = torch.device("cuda")


def load(name, part):
    descriptors = np.load(f"artifacts/descriptors/{name}/{part}.npy")
    return torch.from_numpy(descriptors).float()


for name in ["netvlad", "salad"]:
    
    folder = f"artifacts/descriptors/{name}"

    train_1 = np.load(f"{folder}/train_1.npy")
    train_2 = np.load(f"{folder}/train_2.npy")
    photos = np.concatenate([train_1, train_2]).astype(np.float32)

    pca = PCA(
        n_components=4096, svd_solver="covariance_eigh"
    )

    pca.fit(photos)
    joblib.dump(pca, f"{folder}/pca.joblib")
    print(name, photos.shape, pca.components_.shape)