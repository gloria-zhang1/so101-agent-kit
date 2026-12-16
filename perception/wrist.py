"""Did the grasped thing come up with the hand? A wrist-camera picture for the run-time model
(perception layer).

The wrist cameras ride on the jaws, so a held thing stays between the jaw tips in their picture
while the table falls away. grasp saves one small picture: the space between the jaw tips from just
above the thing before the descent (left half) and after the lift (right half). The thing in the
right half means it came up with the hand.

This is the third holding signal, beside the jaw position against its empty close and the jaw's
current, and the only one that works for a soft thing squashed flat: a plush ear closes the jaw as
far as nothing does. It is a picture, not a verdict. On 2026-12-13 a pixel-difference verdict tuned
in the twin called a pencil left on the table "moved with the hand" (the closing jaw and the table
change the view as much as a held thing does), so the run-time model reads the picture itself.

The jaw-tip boxes live in wrist_boxes.json (fractions of each picture).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

BOXES = json.loads(Path(__file__).with_name("wrist_boxes.json").read_text())
SIDE_PX = 160


def box_for(station_kind, camera):
    return BOXES[station_kind][camera]


def crop(image, box):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    return image[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def side_by_side(before, after, box):
    """The jaw-tip view before the descent, then after the lift, as one small picture."""
    a, b = (cv2.resize(crop(x, box), (SIDE_PX, SIDE_PX), interpolation=cv2.INTER_AREA) for x in (before, after))
    return np.hstack([a, np.full((SIDE_PX, 4, 3), 255, np.uint8), b])
