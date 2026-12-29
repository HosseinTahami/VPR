"""The real test sets for extension 6.6. All rows are reported, whatever the result."""

import json
from argparse import Namespace
from pathlib import Path

import torch

from adaptive.layer import set_amounts, use_mixed_norm
from adaptive.train import MixedDescriptor
from evaluation import evaluate_benchmarks
from models import ResNetDescriptor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
options = Namespace(eval_batch_size=64, num_workers=8, positive_dist_threshold=25)

# name of the row, folder of the model, amount of own statistics
# (the amounts were chosen on validation; None = the amounts learned in training)
ROWS = [
    ("GeM", "final_gem", 0.0),
    ("GeM + 10%", "final_gem", 0.1),
    ("NetVLAD", "final_netvlad", 0.0),
    ("NetVLAD + 30%", "final_netvlad", 0.3),
    ("SALAD", "final_salad", 0.0),
    ("SALAD + 10%", "final_salad", 0.1),
    ("SALAD weather_plain", "weather_plain", 0.0),
    ("SALAD weather_mix", "weather_mix", None),
]

results = {}
for row, folder, amount in ROWS:
    checkpoint = torch.load(f"artifacts/{folder}/best.pt", map_location="cpu", weights_only=False)
    model_class = MixedDescriptor if amount is None else ResNetDescriptor
    model = model_class(
        aggregation=checkpoint["aggregation"],
        backbone_training=checkpoint["backbone_training"],
        backbone_name="resnet18",
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if amount:  # with 0 we keep the normal BatchNorm
        use_mixed_norm(model)
        set_amounts(model, [amount] * 15)
    model.to(device).eval()

    print(f"\n{row}")
    results[row] = evaluate_benchmarks(model, Path("data"), device, options)
    Path("results").mkdir(exist_ok=True)
    Path("results/conditions_seed42.json").write_text(json.dumps(results, indent=2))

print(f"\n{'R@1':22}{'SF-XS':>8}{'Tokyo':>8}{'snow':>8}{'rain':>8}{'sun':>8}{'night':>8}{'overcast':>10}")
for row, sets in results.items():
    values = [metrics["R@1"] for subsets in sets.values() for metrics in subsets.values()]
    print(f"{row:22}" + "".join(f"{value:8.1f}" for value in values[:-1]) + f"{values[-1]:10.1f}")
