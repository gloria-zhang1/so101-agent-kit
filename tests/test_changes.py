"""The "what moved" check's picture comparison, offline (eval digest, fix 1): a shadow is not a thing, and
a thing that moves is found where it was and where it went."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from perception import changes  # noqa: E402


def _table():
    rng = np.random.default_rng(0)
    image = np.full((240, 320, 3), (90, 140, 190), np.uint8)              # wood-coloured table
    noise = rng.integers(-6, 7, image.shape)
    return np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)


def test_a_shadow_is_not_reported_but_a_thing_is():
    before = _table()
    shaded = before.copy()
    shaded[60:140, 40:120] = (shaded[60:140, 40:120] * 0.55).astype(np.uint8)   # a shadow: darker, same colour
    moved = before.copy()
    moved[100:140, 200:240] = (40, 40, 200)                               # a red thing put down
    valid = np.ones(before.shape[:2], bool)
    assert changes.compare(before, shaded, valid=valid, min_mm=0) == []
    regions = changes.compare(before, moved, valid=valid, min_mm=0)
    assert len(regions) == 1 and regions[0]["box_px"][0] >= 190 and regions[0]["box_px"][2] <= 250


def test_ignored_pixels_are_never_reported():
    before = _table()
    after = before.copy()
    after[100:140, 200:240] = (40, 40, 200)
    valid = np.ones(before.shape[:2], bool)
    ignore = np.zeros(before.shape[:2], bool)
    ignore[80:160, 180:260] = True                                        # where an arm is
    assert changes.compare(before, after, ignore, valid=valid, min_mm=0) == []
