"""Validation R@1 on normal and changed photos, for the models of train.py."""

import sys

from adaptive.check import compare, device
from adaptive.layer import mixed_layers, use_mixed_norm
from adaptive.train import load_trained


def percent(amounts):
    return " ".join(f"{100 * amount:.0f}%" for amount in amounts)


for folder in sys.argv[1:]:
    model, kind, epoch = load_trained(folder)
    if kind == "plain":
        use_mixed_norm(model)  # all the amounts are 0, so nothing changes
    model.to(device).eval()

    amounts = [layer.amount.item() for layer in mixed_layers(model)]
    print(f"\n{folder} ({kind}, epoch {epoch})")
    if kind == "mix2":
        print("mean, first to last layer:    ", percent(amounts))
        print("variance, first to last layer:", percent(layer.amount_var.item() for layer in mixed_layers(model)))
    else:
        print("amounts, first to last layer:", percent(amounts))
    compare(model, {"as trained": amounts})
