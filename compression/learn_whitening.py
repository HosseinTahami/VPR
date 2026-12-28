import joblib
import numpy as np
from scipy.linalg import eigh

for name in ["netvlad", "salad"]:
    folder = f"artifacts/descriptors/{name}"
    pca = joblib.load(f"{folder}/pca.joblib")

    
    photos_1 = pca.transform(
        np.load(f"{folder}/train_1.npy").astype(np.float32)
    ).astype(np.float64)

    
    photos_2 = pca.transform(
        np.load(f"{folder}/train_2.npy").astype(np.float32)
    ).astype(np.float64)

    difference = photos_1 - photos_2
    same_place = difference.T @ difference / len(difference)

    photos_1_sim = photos_1.T @ photos_1
    photos_2_sim = photos_2.T @ photos_2
    all_photos = (photos_1_sim + photos_2_sim) / (2 * len(photos_1))

    strength, directions = eigh(all_photos, same_place)

    directions = directions[:, ::-1].astype(np.float32)
    np.save(f"{folder}/whitening.npy", directions)
    print(name, directions.shape)