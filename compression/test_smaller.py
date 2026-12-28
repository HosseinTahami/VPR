import json
from pathlib import Path

import joblib
import numpy as np

from datasets.test_dataset import benchmark_sets
from datasets.transforms import list_images
from evaluation import recall_at_n

SIZES = [128, 256, 512, 1024, 2048, 4096]


def load(name, part):
    return np.load(f"artifacts/descriptors/{name}/{part}.npy").astype(np.float32)


def cut(descriptors, size):
    small = descriptors[:, :size]
    return small / np.linalg.norm(small, axis=1, keepdims=True)


results = {}
for name in ["netvlad", "salad"]:
    pca = joblib.load(f"artifacts/descriptors/{name}/pca.joblib")
    learned = np.load(f"artifacts/descriptors/{name}/whitening.npy")
    strength = np.maximum(pca.explained_variance_, 1e-10)
    results[name] = {}

    def three_methods(descriptors):
        numbers = pca.transform(descriptors)
        return {
            "PCA": numbers,
            "PCA with whitening": numbers / np.sqrt(strength),
            "learned whitening": numbers @ learned,
        }

    for set_name, database_folder, query_sets in benchmark_sets(Path("data")):
        database_paths = list_images(database_folder)
        database = load(name, f"{set_name}_database")
        database_small = three_methods(database)

        for subset, query_folder in query_sets:
            query_paths = list_images(query_folder)
            queries = load(name, f"{set_name}_{subset}")
            queries_small = three_methods(queries)

            recall = recall_at_n(database, queries, database_paths, query_paths, 25)
            table = {"original": recall["R@1"]}

            for method in database_small:
                table[method] = {}
                for size in SIZES:
                    recall = recall_at_n(
                        cut(database_small[method], size), cut(queries_small[method], size),
                        database_paths, query_paths, 25,
                    )
                    table[method][size] = recall["R@1"]

            results[name][f"{set_name} {subset}"] = table
            print(f"\n{name}, {set_name} {subset}: original {table['original']}")
            for method in database_small:
                print(f"  {method}: {list(table[method].values())}")

Path("results").mkdir(exist_ok=True)
Path("results/smaller_descriptors.json").write_text(json.dumps(results, indent=2))