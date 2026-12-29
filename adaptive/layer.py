"""BatchNorm that mixes the fixed statistics with the photo's own statistics."""

import torch
from torch import nn


class MixedNorm(nn.Module):

    def __init__(self, batch_norm, two_amounts=False):
        super().__init__()
        self.batch_norm = batch_norm
        # 0 = only the fixed statistics (today), 1 = only the photo's own
        self.amount = nn.Parameter(torch.tensor(0.0))

        # With two amounts, the variance gets its own one.
        # Without it, "amount" is used for both the mean and the variance.
        self.amount_var = nn.Parameter(torch.tensor(0.0)) if two_amounts else None

    def forward(self, x):
        numbers = x.float()

        # The photo's own statistics, for each map
        own_mean = numbers.mean(dim=(2, 3), keepdim=True)
        own_var = numbers.var(dim=(2, 3), keepdim=True, unbiased=False)

        # The fixed statistics, saved in the model (from ImageNet)
        fixed_mean = self.batch_norm.running_mean.view(1, -1, 1, 1)
        fixed_var = self.batch_norm.running_var.view(1, -1, 1, 1)

        # Mix them
        a = self.amount
        b = self.amount if self.amount_var is None else self.amount_var
        mean = (1 - a) * fixed_mean + a * own_mean
        var = (1 - b) * fixed_var + b * own_var

        # The rest is the same as in BatchNorm:
        # (numbers - mean) / spread * weight + bias, in one step to save GPU memory
        weight = self.batch_norm.weight.view(1, -1, 1, 1)
        bias = self.batch_norm.bias.view(1, -1, 1, 1)
        scale = weight / (var + self.batch_norm.eps).sqrt()
        return (numbers * scale + (bias - mean * scale)).to(x.dtype)


def use_mixed_norm(module, two_amounts=False):
    """Replace every BatchNorm layer of the model."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, MixedNorm(child, two_amounts))
        else:
            use_mixed_norm(child, two_amounts)


def mixed_layers(model):
    """The 15 layers we use, from the first to the last (layer4 is not used)."""
    return [
        module
        for name, module in model.named_modules()
        if isinstance(module, MixedNorm) and "layer4" not in name
    ]


def set_amounts(model, amounts):
    with torch.no_grad():
        for layer, amount in zip(mixed_layers(model), amounts):
            layer.amount.fill_(amount)
