"""Validation R@1 on normal and changed photos, for several amounts. No training."""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from adaptive.layer import set_amounts, use_mixed_norm
from adaptive.conditions import CHANGES
from datasets.train_dataset import group_gsv_images
from datasets.transforms import make_transform
from models import ResNetDescriptor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# The same split and the same validation photos as in the training
places = group_gsv_images(Path("data/gsv_xs/train"), 4)
shuffled_ids = np.random.default_rng(42).permutation(sorted(places))
validation_count = round(len(places) * 0.1)
validation_ids = sorted(shuffled_ids[:validation_count].tolist())
training_ids = sorted(shuffled_ids[validation_count:].tolist())
rng = random.Random(42)
pairs = [rng.sample(places[place_id], 2) for place_id in validation_ids]


class Photos(Dataset):
    def __init__(self, paths, change=None):
        self.paths, self.change, self.transform = paths, change, make_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB").resize((224, 224))
        if self.change is not None:
            # The same photo always gets the same change, for every model
            random.seed(i)
            np.random.seed(i)
            image = self.change(image)
        return self.transform(image)


def load_model(folder):
    checkpoint = torch.load(f"artifacts/{folder}/best.pt", map_location="cpu", weights_only=False)
    model = ResNetDescriptor(
        aggregation=checkpoint["aggregation"],
        backbone_training=checkpoint["backbone_training"],
        backbone_name="resnet18",
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    use_mixed_norm(model)
    return model.to(device).eval(), checkpoint["similarity_margin"]


def descriptors(model, photos, settings):
    """The descriptors of all photos, one table for each setting."""
    tables = {name: [] for name in settings}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for images in DataLoader(photos, batch_size=64, num_workers=6):
            images = images.to(device)
            for name, amounts in settings.items():
                set_amounts(model, amounts)
                tables[name].append(model(images).half().cpu())
    return {name: torch.cat(parts) for name, parts in tables.items()}


def recall_at_1(queries, gallery):
    gallery = gallery.to(device).float()
    right = 0
    for start in range(0, len(queries), 256):
        first = (queries[start:start + 256].to(device).float() @ gallery.T).argmax(dim=1).cpu()
        right += (first == torch.arange(start, start + len(first))).sum().item()
    return 100 * right / len(queries)


def compare(model, settings):
    """settings: a name and the 15 amounts, for each row of the table."""
    gallery = descriptors(model, Photos([pair[0] for pair in pairs]), settings)
    rows = {name: [] for name in settings}
    for change in [None, *CHANGES.values()]:
        queries = descriptors(model, Photos([pair[1] for pair in pairs], change), settings)
        for name in settings:
            rows[name].append(recall_at_1(queries[name], gallery[name]))
    print(f"{'own statistics':16}" + "".join(f"{title:>9}" for title in ["normal", *CHANGES, "changed"]))
    for name, values in rows.items():
        values.append(sum(values[1:]) / len(CHANGES))  # the average of the 4 changes
        print(f"{name:16}" + "".join(f"{value:9.2f}" for value in values), flush=True)


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        model, _ = load_model(folder)
        print(f"\n{folder}")
        compare(model, {f"{percent}%": [percent / 100] * 15 for percent in (0, 10, 20, 30, 40, 50)})
