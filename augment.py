"""Training-only image augmentation: the real-robot stand-in for the sim's CameraJitter.

A real frame can't be re-rendered from another camera pose, so each sampled frame is
instead shifted a few pixels (edge-padded, as in DrQ and Diffusion Policy) and given a
small brightness, contrast and saturation change. Hue is left alone: tasks name colours
("the purple cube"), and a hue shift would teach the model that the words don't matter.
Live frames are never augmented.
"""
import numpy as np

GRAY = np.array([0.299, 0.587, 0.114], np.float32)


def augment(images, rng, max_shift=8, brightness=0.2, contrast=0.2, saturation=0.2):
    """(B, H, W, 3) uint8 -> the same shape, each image shifted and colour-jittered on its own.

    max_shift is in pixels each way; brightness, contrast and saturation are the
    half-widths of uniform scale factors around 1."""
    b, h, w, _ = images.shape
    if max_shift:
        s = max_shift
        padded = np.pad(images, ((0, 0), (s, s), (s, s), (0, 0)), mode='edge')
        dy, dx = rng.integers(0, 2 * s + 1, (2, b))
        shifted = np.stack([padded[i, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(b)])
    else:
        shifted = images

    def factor(half_width):
        return rng.uniform(1 - half_width, 1 + half_width, (b, 1, 1, 1)).astype(np.float32)

    x = shifted.astype(np.float32) * factor(brightness)
    mean = (x @ GRAY).mean(axis=(1, 2))[:, None, None, None]
    x = (x - mean) * factor(contrast) + mean
    gray = (x @ GRAY)[..., None]
    x = (x - gray) * factor(saturation) + gray
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)
