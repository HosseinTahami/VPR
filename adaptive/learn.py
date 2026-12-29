"""Learn the 15 amounts, one for each layer. All the other weights stay frozen."""

import random
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from adaptive.check import compare, device, load_model, places, training_ids
from adaptive.layer import mixed_layers, set_amounts
from adaptive.conditions import CHANGES
from datasets.transforms import make_transform
from utils import standard_contrastive_loss

STEPS, PLACES_PER_BATCH, PHOTOS_PER_PLACE = 500, 16, 4


class ChangedPlaces(Dataset):
    """4 photos of each place. Each photo is changed with a chance of 50%."""

    def __init__(self):
        self.transform = make_transform()

    def __len__(self):
        return len(training_ids)

    def __getitem__(self, i):
        images = []
        for path in random.sample(places[training_ids[i]], PHOTOS_PER_PLACE):
            image = Image.open(path).convert("RGB").resize((224, 224))
            if random.random() < 0.5:
                image = random.choice(list(CHANGES.values()))(image)
            images.append(self.transform(image))
        return torch.stack(images), torch.full((PHOTOS_PER_PLACE,), i)


def seed_worker(worker_id):
    # Without this, all workers make the same random numbers
    import numpy as np
    np.random.seed(torch.initial_seed() % 2**32)


def learn(folder):
    torch.manual_seed(42)
    model, margin = load_model(folder)

    # Freeze everything, then learn only the 15 amounts
    model.requires_grad_(False)
    amounts = [layer.amount.requires_grad_(True) for layer in mixed_layers(model)]
    set_amounts(model, [0.1] * len(amounts))
    optimizer = torch.optim.Adam(amounts, lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    loader = DataLoader(
        ChangedPlaces(), batch_size=PLACES_PER_BATCH, shuffle=True, num_workers=6, worker_init_fn=seed_worker
    )
    for step, (images, labels) in enumerate(loader, start=1):
        images, labels = images.flatten(0, 1).to(device), labels.flatten().to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            descriptors = model(images)
        loss = standard_contrastive_loss(descriptors, labels, margin)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # An amount must stay between 0 and 1
        with torch.no_grad():
            for amount in amounts:
                amount.clamp_(0, 1)
        if step % 100 == 0:
            print(f"step {step}: loss {loss.item():.3f}, average amount {torch.stack(amounts).mean().item():.2f}", flush=True)
        if step == STEPS:
            break
    return model, [amount.item() for amount in amounts]


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        print(f"\n{folder}")
        model, learned = learn(folder)
        print("learned amounts, first to last layer:", " ".join(f"{100 * amount:.0f}%" for amount in learned))
        compare(model, {"0%": [0.0] * 15, "learned": learned})
