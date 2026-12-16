"""Where a thing is, how big and which way it lies, from one tower picture (perception layer, step 5).

The run-time model sees the pictures and names a thing by a box around it or a pixel on it. locate
turns that into numbers the skills take, all in the station board frame (mm). Yaw is in the table
frame that across_deg uses: 0 = left to right in the tower picture, 90 = away from the arms.

The things are never-seen and unmarked: no markers on objects (the project's ChArUco sheet is for
calibrating the cameras only). The outline comes from SAM 2.1 (small, on the Mac's GPU), prompted by
the model's box or pixel; GrabCut stands in where SAM is not installed. The height still comes from
the model or a touch (descend); height from a second camera view is the next step.

- at_pixel(image, px, height_mm=None): segments the thing around the pixel (OpenCV GrabCut). The
  outline's lower edge in the picture is where the thing meets the table; its upper edge is the far
  top edge, at the thing's height. With height_mm (the model's estimate, or a descend measurement)
  the footprint follows. Without it, the height is the one that makes the footprint about as deep as
  it is wide, and the result says so.
Every estimate carries uncertainty_mm and the method, so the model knows how far to trust it.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from perception import tower



def _table_yaw(direction_board):
    """Table-frame angle (deg, 0-180) of a board direction lying on the table: 0 = +x, 90 = -y (away)."""
    return float(math.degrees(math.atan2(-direction_board[1], direction_board[0])) % 180.0)


SAM_CHECKPOINT = ("facebook/sam2.1-hiera-small", "sam2.1_hiera_small.pt")
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
_SAM = {}


def sam():
    """The SAM 2.1 predictor, loaded once per process; None where SAM or its checkpoint is not installed
    (nothing is downloaded here), or LOCATE_SEGMENTER=grabcut."""
    import os
    if os.environ.get("LOCATE_SEGMENTER") == "grabcut":
        return None
    if "predictor" not in _SAM:
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            checkpoint = hf_hub_download(*SAM_CHECKPOINT, local_files_only=True)
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _SAM["predictor"] = SAM2ImagePredictor(build_sam2(SAM_CONFIG, checkpoint, device=device))
        except Exception as error:  # noqa: BLE001 - fall back to GrabCut, and say so
            _SAM["predictor"], _SAM["why_not"] = None, f"{type(error).__name__}: {error}"
    return _SAM["predictor"]


def _outline(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)[:, 0, :] if contours else np.empty((0, 2), int)


def segment_sam(image, px=None, *, box=None):
    """SAM 2.1's mask for the thing in box and/or at pixel px, its outline and SAM's own score."""
    predictor = sam()
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    kwargs = {}
    if box is not None:
        kwargs["box"] = np.asarray(box, float)
    if px is not None:
        kwargs.update(point_coords=np.asarray([px], float), point_labels=np.array([1]))
    masks, scores, _ = predictor.predict(multimask_output=box is None, **kwargs)
    best = int(np.argmax(scores))
    mask = masks[best].astype(np.uint8)
    count, labels = cv2.connectedComponents(mask)
    if count > 2:                                    # keep the largest piece
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = (labels == int(np.argmax(sizes))).astype(np.uint8)
    return mask, _outline(mask), float(scores[best])


def sam_candidates(image, px=None, *, box=None):
    """All of SAM's masks for a prompt (a pixel gives a part, the whole thing and more), with scores."""
    predictor = sam()
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    kwargs = {}
    if box is not None:
        kwargs["box"] = np.asarray(box, float)
    if px is not None:
        kwargs.update(point_coords=np.asarray([px], float), point_labels=np.array([1]))
    masks, scores, _ = predictor.predict(multimask_output=True, **kwargs)
    return [(m.astype(np.uint8), float(sc)) for m, sc in zip(masks, scores)]


def sam_candidates_at(image, points):
    """SAM's masks for each of several one-pixel prompts on one picture (encoded once): (mask, score, point)."""
    predictor = sam()
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    out = []
    for px in points:
        masks, scores, _ = predictor.predict(point_coords=np.asarray([px], float), point_labels=np.array([1]),
                                             multimask_output=True)
        out += [(m.astype(np.uint8), float(sc), px) for m, sc in zip(masks, scores)]
    return out


def segment(image, px=None, *, box=None, window=90, grow=3):
    """The thing's mask and outline. box [x0, y0, x1, y1] (pixels around the thing, from the model)
    is the reliable prompt: GrabCut is built for it. A lone pixel works for things that stand apart:
    GrabCut in a window around it, grown while the thing runs past the window's edge."""
    h, w = image.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = (int(round(c)) for c in box)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        gc = np.zeros((h, w), np.uint8)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(image, gc, (x0, y0, x1 - x0, y1 - y0), bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
        if px is not None:
            cv2.circle(gc, (int(round(px[0])), int(round(px[1]))), 3, cv2.GC_FGD, -1)
            cv2.grabCut(image, gc, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        count, labels = cv2.connectedComponents(fg)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = (labels == int(np.argmax(sizes))).astype(np.uint8)
        else:
            mask = fg
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        outline = max(contours, key=cv2.contourArea)[:, 0, :] if contours else np.empty((0, 2), int)
        return mask, outline
    u, v = int(round(px[0])), int(round(px[1]))
    mask = None
    for _ in range(grow):
        half = window // 2
        x0, y0, x1, y1 = max(0, u - half), max(0, v - half), min(w, u + half), min(h, v + half)
        gc = np.full((h, w), cv2.GC_BGD, np.uint8)
        gc[y0:y1, x0:x1] = cv2.GC_PR_BGD
        gc[max(0, y0 + 4):y1 - 4, max(0, x0 + 4):x1 - 4] = cv2.GC_PR_FGD
        cv2.circle(gc, (u, v), 4, cv2.GC_FGD, -1)
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(image, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        count, labels = cv2.connectedComponents(fg)
        mask = (labels == labels[v, u]).astype(np.uint8) if count > 1 and labels[v, u] else fg
        border = np.concatenate([mask[y0, x0:x1], mask[y1 - 1, x0:x1], mask[y0:y1, x0], mask[y0:y1, x1 - 1]])
        if border.mean() < 0.15:                      # the thing fits inside the window
            break
        window = int(window * 1.5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea)[:, 0, :] if contours else np.empty((0, 2), int)
    return mask, outline


def _envelopes(mask):
    """Per image column of the mask: its lowest and highest pixel (the near-bottom and far-top edges)."""
    cols = np.where(mask.any(axis=0))[0]
    lower = [(c, int(np.max(np.where(mask[:, c])[0]))) for c in cols]
    upper = [(c, int(np.min(np.where(mask[:, c])[0]))) for c in cols]
    return lower, upper


def _footprint(lower, upper, height_mm):
    """Table points of the base: the near-bottom edge on the table, plus the far-top edge dropped
    straight down from height_mm."""
    pts = []
    for (u, v) in lower[::2]:
        try:
            pts.append(tower.table_point([u, v], 0.0)[:2])
        except ValueError:
            continue
    for (u, v) in upper[::2]:
        try:
            pts.append(tower.table_point([u, v], height_mm)[:2])
        except ValueError:
            continue
    return np.asarray(pts, float)


def _box(points):
    (cx, cy), (a, b), angle = cv2.minAreaRect(points.astype(np.float32))
    corners = cv2.boxPoints(((cx, cy), (a, b), angle))
    # boxPoints runs p0->p1 along the rectangle's second size and p1->p2 along its first.
    long_edge = corners[2] - corners[1] if a >= b else corners[1] - corners[0]
    return np.array([cx, cy]), (max(a, b), min(a, b)), long_edge


def at_pixel(image, px=None, height_mm=None, box=None):
    """Locate the thing under pixel px, or inside box [x0, y0, x1, y1] (better). Returns centre_board_mm
    (on the table under the thing's centre), footprint_mm [long, short], yaw_deg (its long side, table
    frame), top_height_mm, uncertainty_mm, method, and outline_px for drawing."""
    if px is None and box is None:
        raise ValueError("Give a pixel on the thing, or a box around it.")
    if sam() is not None:
        mask, outline, score = segment_sam(image, px, box=box)
        segmenter = f"SAM 2.1 small (score {score:.2f})"
    else:
        mask, outline = segment(image, px, box=box)
        segmenter = "GrabCut (SAM not available: " + _SAM.get("why_not", "switched off") + ")"
    if mask.sum() < 30:
        raise ValueError("Nothing stands out from the table at that pixel.")
    lower, upper = _envelopes(mask)
    if height_mm is None:
        best = None
        for h in range(5, 205, 5):                   # the height that makes the footprint as deep as wide
            pts = _footprint(lower, upper, float(h))
            if len(pts) < 4:
                continue
            _, (long_mm, short_mm), _ = _box(pts)
            score = abs(long_mm - short_mm) / max(long_mm, 1.0)
            if best is None or score < best[0]:
                best = (score, float(h))
        if best is None:
            raise ValueError("The thing's outline is outside the calibrated part of the picture.")
        height = best[1]
        method = ("outline, height GUESSED from a squarish footprint: good for cubes, wrong by up to 12 cm for long or "
                  "flat things in the twin. Give height_mm, or measure the top with descend.")
        uncertainty = 60.0
    else:
        height, method, uncertainty = float(height_mm), "outline at the given height", 8.0
    pts = _footprint(lower, upper, height)
    if len(pts) < 4:
        raise ValueError("The thing's outline is outside the calibrated part of the picture.")
    centre_xy, (long_mm, short_mm), long_edge = _box(pts)
    table = tower.on_table([centre_xy[0], centre_xy[1], 0.0])
    return dict(centre_board_mm=np.round(table, 1).tolist(), footprint_mm=[round(long_mm, 1), round(short_mm, 1)],
                yaw_deg=round(_table_yaw(long_edge), 1), top_height_mm=round(height, 1),
                uncertainty_mm=uncertainty, method=f"{segmenter}; {method}", outline_px=outline[::4].tolist(),
                pixel_area=int(mask.sum()))
