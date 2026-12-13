import numpy as np

from augment import augment


def frames(b=6, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (b, 180, 320, 3), dtype=np.uint8)


def test_keeps_shape_and_dtype():
    out = augment(frames(), np.random.default_rng(1))
    assert out.shape == (6, 180, 320, 3) and out.dtype == np.uint8


def test_all_off_is_identity():
    x = frames()
    out = augment(x, np.random.default_rng(1), max_shift=0, brightness=0, contrast=0, saturation=0)
    assert (out == x).all()


def test_shift_moves_content_by_at_most_max_shift():
    x = frames(b=20)
    out = augment(x, np.random.default_rng(1), max_shift=8, brightness=0, contrast=0, saturation=0)
    found = []
    for i in range(len(x)):
        hits = [(dy, dx) for dy in range(-8, 9) for dx in range(-8, 9)
                if (out[i, 20:160, 20:300] == x[i, 20 - dy:160 - dy, 20 - dx:300 - dx]).all()]
        assert len(hits) == 1
        found.append(hits[0])
    assert len(set(found)) > 1  # each image gets its own shift


def test_gray_stays_gray():
    """Brightness, contrast and saturation never add a tint: a gray frame stays gray (no hue shift)."""
    x = np.full((8, 180, 320, 3), 128, np.uint8)
    out = augment(x, np.random.default_rng(1), max_shift=0)
    assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()
    assert len(np.unique(out[:, 0, 0, 0])) > 1  # but brightness does vary per image
