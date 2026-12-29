import joblib
import json
from pathlib import Path


import numpy as np
import torch
import torch.nn.functional as F

device = torch.device("cuda")


def load(name, part):
    descriptors = np.load(f"artifacts/descriptors/{name}/{part}.npy")
    return torch.from_numpy(descriptors).float()


def validation_r1(gallery, queries):
    gallery = gallery.to(device)
    right = 0
    for i in range(0, len(queries), 256):
        q = queries[i : i + 256].to(device)
        best = (q @ gallery.T).argmax(dim=1).cpu()
        right += (best == torch.arange(i, i + len(q))).sum().item()
    return 100 * right / len(queries)


def make_smaller(descriptors, pca, size, whitening=False):
    
    small = descriptors[:, :size]

    if whitening:
        strength = np.maximum(pca.explained_variance_[:size], 1e-10)
        small = small / np.sqrt(strength)

    return F.normalize(torch.from_numpy(small), dim=1)


all_results = {}

for name in ["netvlad", "salad"]:
    pca = joblib.load(f"artifacts/descriptors/{name}/pca.joblib")
    gallery = load(name, "val_gallery")
    queries = load(name, "val_queries")

    original = validation_r1(gallery, queries)
    print(f"{name}, original: {original:.2f}")

    all_results[name] = {
        "original": original, "PCA": {}, "PCA with whitening": {}, "learned whitening": {}
    }

    gallery_pca_applied = pca.transform(gallery.numpy())
    queries_pca_applied = pca.transform(queries.numpy())

    learned = np.load(f"artifacts/descriptors/{name}/whitening.npy")
    gallery_learned = gallery_pca_applied @ learned
    queries_learned = queries_pca_applied @ learned

    for size in [128, 256, 512, 1024, 2048, 4096]:
        results = []
        for whitening in [False, True]:
            
            small_gallery = make_smaller(
                gallery_pca_applied, pca, size, whitening
            )

            small_queries = make_smaller(
                queries_pca_applied, pca, size, whitening
            )
            
            results.append(validation_r1(small_gallery, small_queries))

        small_gallery = make_smaller(gallery_learned, pca, size)
        small_queries = make_smaller(queries_learned, pca, size)
        results.append(validation_r1(small_gallery, small_queries))

        all_results[name]["PCA"][size] = results[0]
        all_results[name]["PCA with whitening"][size] = results[1]
        all_results[name]["learned whitening"][size] = results[2]

        print(f"{name}, {size} numbers: PCA {results[0]:.2f}, "
              f"with whitening {results[1]:.2f}, learned whitening {results[2]:.2f}")

Path("results/smaller_validation.json").write_text(json.dumps(all_results, indent=2))