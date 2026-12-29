"""Train a model with changed photos, with or without our mixed BatchNorm.

    python -m adaptive.train plain ...   normal BatchNorm
    python -m adaptive.train mix ...     mixed BatchNorm, one learnable amount per layer (15)
    python -m adaptive.train mix2 ...    one amount for the mean and one for the variance (30)

The dots are the same options as for main.py.
"""

import random
import sys

import torch

import training as training_code
from adaptive.layer import mixed_layers, use_mixed_norm
from adaptive.conditions import CHANGES
from datasets.transforms import make_transform
from main import main
from models import ResNetDescriptor


class RandomChange:
    """Half of the photos become night, rain, snow or sun."""

    def __call__(self, image):
        if random.random() < 0.5:
            return random.choice(list(CHANGES.values()))(image)
        return image


def transform_with_changes(training=False):
    transform = make_transform(training)
    if training:
        transform.transforms.insert(1, RandomChange())  # after the resize
    return transform


class MixedDescriptor(ResNetDescriptor):
    """The same model, but every BatchNorm layer is our mixed one."""

    two_amounts = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        use_mixed_norm(self, self.two_amounts)
        with torch.no_grad():
            for amount in self.amounts():
                amount.fill_(0.1)

    def amounts(self):
        """All the learnable amounts: 15, or 30 with two amounts."""
        layers = mixed_layers(self)
        amounts = [layer.amount for layer in layers]
        if self.two_amounts:
            amounts += [layer.amount_var for layer in layers]
        return amounts

    def forward(self, images):
        # An amount must stay between 0 and 1
        with torch.no_grad():
            for amount in self.amounts():
                amount.clamp_(0, 1)
        return super().forward(images)


class MixedDescriptor2(MixedDescriptor):
    """One amount for the mean and one for the variance."""

    two_amounts = True


MODELS = {"plain": ResNetDescriptor, "mix": MixedDescriptor, "mix2": MixedDescriptor2}


def load_trained(folder):
    """Load a model of this file. The names of its weights tell us which kind it is."""
    checkpoint = torch.load(f"artifacts/{folder}/best.pt", map_location="cpu", weights_only=False)
    weights = checkpoint["model_state_dict"]
    kind = "plain"
    if "backbone.bn1.amount" in weights:
        kind = "mix"
    if "backbone.bn1.amount_var" in weights:
        kind = "mix2"
    model = MODELS[kind](
        aggregation=checkpoint["aggregation"],
        backbone_training=checkpoint["backbone_training"],
        backbone_name="resnet18",
    )
    model.load_state_dict(weights)
    return model, kind, checkpoint["epoch"]


if __name__ == "__main__":
    # The training code stays the same: we only give it another transform and another model
    training_code.make_transform = transform_with_changes
    training_code.ResNetDescriptor = MODELS[sys.argv[1]]
    main(sys.argv[2:])
