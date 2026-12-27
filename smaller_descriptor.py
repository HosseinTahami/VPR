import joblib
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


def make_smaller(descriptors, pca, size):
    average = torch.from_numpy(pca.mean_)
    directions = torch.from_numpy(pca.components_[:size])

    small = (descriptors - average) @ directions.T
    return F.normalize(small, dim=1)


for name in ["netvlad", "salad"]:
    pca = joblib.load(f"artifacts/descriptors/{name}/pca.joblib")
    gallery = load(name, "val_gallery")
    queries = load(name, "val_queries")
    print(f"{name}, original: {validation_r1(gallery, queries):.2f}")

    for size in [128, 256, 512, 1024, 2048, 4096]:
        small_gallery = make_smaller(gallery, pca, size)
        small_queries = make_smaller(queries, pca, size)
        print(f"{name}, {size} numbers: {validation_r1(small_gallery, small_queries):.2f}")