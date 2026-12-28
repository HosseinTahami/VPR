import random
from pathlib import Path

import numpy as np
import torch

from evaluation import extract_descriptors
from models import ResNetDescriptor

from datasets.train_dataset import group_gsv_images
from datasets.test_dataset import benchmark_sets
from datasets.train_dataset import group_gsv_images
from datasets.transforms import list_images

places = group_gsv_images(
    Path("data/gsv_xs/train"), 4
)

shuffled_ids = np.random.default_rng(42).permutation(sorted(places))

val_count = round(len(places) * 0.1)
validation_ids = sorted(shuffled_ids[:val_count].tolist())

training_ids = shuffled_ids[val_count:].tolist()


def two_photos(place_ids):
    """
        Two photos of each place: 
            Row 'i' of both lists is the same place
    """
    rng = random.Random(42)
    pairs = [rng.sample(places[place_id], 2) for place_id in place_ids]
    first_list = [pair[0] for pair in pairs]
    second_list = [pair[1] for pair in pairs]
    return first_list, second_list 


photos = {}
photos["train_1"], photos["train_2"] = two_photos(training_ids)
photos["val_gallery"], photos["val_queries"] = two_photos(validation_ids)

for set_name, database_folder, query_sets in benchmark_sets(Path("data")):
    photos[f"{set_name}_database"] = list_images(database_folder)
    for subset, query_folder in query_sets:
        photos[f"{set_name}_{subset}"] = list_images(query_folder)



MODELS = {
    "netvlad": "baseline_netvlad",
    "salad": "baseline_salad_adamw"
}

device = torch.device("cuda")

for name, folder in MODELS.items():
    
    checkpoint = torch.load(f"artifacts/{folder}/best.pt", map_location="cpu", weights_only=False)

    model = ResNetDescriptor(
        aggregation=name,
        backbone_training="conv3,conv4",
        backbone_name="resnet18"
    )
    
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    output = Path(f"artifacts/descriptors/{name}")
    output.mkdir(parents=True, exist_ok=True)

    for part, paths in photos.items():
        descriptors = extract_descriptors(model, paths, device, 64, 8)

        np.save(output / f"{part}.npy", descriptors.astype(np.float16))
        print(name, part, descriptors.shape)