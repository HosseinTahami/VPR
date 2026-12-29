"""The real test sets for the trainings of train.py.

    python -m adaptive.seed_test final_salad weather_plain weather_mix ...
"""

import json
import sys
from argparse import Namespace
from pathlib import Path

import torch

from adaptive.train import load_trained
from evaluation import evaluate_benchmarks

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
options = Namespace(eval_batch_size=64, num_workers=8, positive_dist_threshold=25)

results = {}
for folder in sys.argv[1:]:
    model, kind, epoch = load_trained(folder)
    print(f"\n{folder} ({kind}, epoch {epoch})")
    results[folder] = evaluate_benchmarks(model.to(device).eval(), Path("data"), device, options)
    Path("results").mkdir(exist_ok=True)
    Path("results/conditions_seeds.json").write_text(json.dumps(results, indent=2))

print(f"\n{'R@1':22}{'SF-XS':>8}{'Tokyo':>8}{'snow':>8}{'rain':>8}{'sun':>8}{'night':>8}{'overcast':>10}")
for folder, sets in results.items():
    values = [metrics["R@1"] for subsets in sets.values() for metrics in subsets.values()]
    print(f"{folder:22}" + "".join(f"{value:8.1f}" for value in values[:-1]) + f"{values[-1]:10.1f}")
