"""Turn a normal photo into night, rain, snow or sun."""

import random

import numpy as np
from PIL import Image, ImageFilter


def to_numbers(image):
    return np.asarray(image, dtype=np.float32) / 255


def to_image(x):
    return Image.fromarray((x.clip(0, 1) * 255).astype(np.uint8))


def streaks(size, amount, length, thickness):
    """Random white dots, stretched into lines: rain (long) or snow (short)."""
    dots = (np.random.rand(size, size) < amount).astype(np.float32)
    lines = np.zeros_like(dots)
    slope = random.uniform(-0.3, 0.3)
    for step in range(length):
        lines = np.maximum(lines, np.roll(dots, (step, int(step * slope)), axis=(0, 1)))
    layer = Image.fromarray((lines * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(thickness))
    return (np.asarray(layer, dtype=np.float32) / 255)[:, :, None]


def night(image):
    x = to_numbers(image)
    bright = x.mean(axis=2, keepdims=True)
    height, width = x.shape[:2]
    # The sky is at the top: make it much darker than the street
    sky = np.linspace(random.uniform(0.15, 0.35), 1, height)[:, None, None] ** 0.7
    dark = x ** random.uniform(1.6, 2.4) * random.uniform(0.25, 0.45) * sky
    dark = 0.6 * dark + 0.4 * bright ** 2 * 0.3 * np.array([0.8, 0.85, 1.1]) * sky
    # Some yellow street lamps
    rows, columns = np.mgrid[0:height, 0:width]
    for _ in range(random.randint(2, 5)):
        row, column = random.uniform(0.15, 0.6) * height, random.uniform(0, 1) * width
        distance = ((rows - row) ** 2 + (columns - column) ** 2)[:, :, None]
        glow = np.exp(-distance / (2 * (random.uniform(0.08, 0.2) * width) ** 2))
        lamp = np.exp(-distance / (2 * (0.012 * width) ** 2))
        colour = np.array([1.0, 0.8, 0.5])
        dark = dark + glow * x * 0.45 * sky ** 3 * colour + (0.06 * glow + lamp) * colour
    return to_image(dark + np.random.normal(0, random.uniform(0.01, 0.04), x.shape))


def rain(image):
    x = to_numbers(image.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 1.5))))
    grey = x.mean(axis=2, keepdims=True)
    x = (0.5 * x + 0.5 * grey) * random.uniform(0.55, 0.8) + 0.08
    lines = streaks(x.shape[0], 0.004, random.randint(10, 20), 0.6)
    return to_image(x + 0.35 * lines)


def snow(image):
    x = to_numbers(image)
    grey = x.mean(axis=2, keepdims=True)
    size = x.shape[0]
    x = 0.45 * x + 0.55 * grey

    # Snow lies on the ground: strong at the bottom, with a soft and uneven border
    noise = Image.fromarray((np.random.rand(8, 8) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    uneven = np.asarray(noise, dtype=np.float32)[:, :, None] / 255 - 0.5
    line = np.linspace(0, 1, size)[:, None, None]
    ground = ((line + 0.25 * uneven - random.uniform(0.5, 0.65)) / 0.2).clip(0, 1)
    white = np.array([0.93, 0.95, 1.0]) * (0.7 + 0.3 * grey)
    x = x * (1 - 0.8 * ground) + white * 0.8 * ground

    # Fog, then small and big flakes
    x = x * 0.8 + 0.17
    small = streaks(size, 0.008, 2, 0.6)
    big = streaks(size, 0.0015, 4, 1.4)
    return to_image(x + 0.6 * small + 1.2 * big)


def sun(image):
    x = to_numbers(image)
    height, width = x.shape[:2]
    x = ((x - 0.45) * random.uniform(1.4, 1.9) + 0.45) * np.array([1.08, 1.02, 0.9])
    rows, columns = np.mgrid[0:height, 0:width]
    row, column = random.uniform(0, 0.3) * height, random.uniform(0, 1) * width
    distance = ((rows - row) ** 2 + (columns - column) ** 2)[:, :, None]
    glare = np.exp(-distance / (2 * (random.uniform(0.15, 0.35) * width) ** 2))
    return to_image(x + 0.7 * glare * np.array([1.0, 0.95, 0.8]))


CHANGES = {"night": night, "rain": rain, "snow": snow, "sun": sun}
