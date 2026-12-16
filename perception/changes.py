"""What changed on the table between two tower pictures: the "what moved" check (eval digest, fix 1).

In sitting 1 of the real eval set, every trial that missed the strict grade had moved something without
noticing: a container bumped, a pen shifted. Where Astra noticed, it put things back. This gives the
run-time model a way to notice: compare the tower picture now with a reference (the trial's start, or a
picture it marked) and list the regions that changed, where they are on the table, and how far each one
seems to have moved. Nothing here knows what the things are; the model looks at the picture and decides
what matters.

Only the table is compared: pixels the tower calibration maps onto the table within the arms' working
area (people and the room behind are left out). Both arms are masked in both pictures, from their joint
angles, so an arm that moved is not reported as a change.
"""
from __future__ import annotations

import cv2
import numpy as np

from perception import tower

# Board millimetres (x across, y toward the arms): the arms' working area and a margin.
TABLE_X_MM = (-420.0, 470.0)
TABLE_Y_MM = (-460.0, 280.0)
ARM_RADIUS_MM = 60.0                # covers the links and their servos
HAND_RADIUS_MM = 100.0              # the last links: the jaws and the wrist camera, which sticks out


def table_mask(shape, step=8):
    """Pixels that look at the table within the working area (and within the tower calibration)."""
    h, w = shape[:2]
    rows, cols = (h + step - 1) // step, (w + step - 1) // step
    ok = np.zeros((rows, cols), np.uint8)
    for j in range(rows):
        for i in range(cols):
            try:
                p = tower.table_point((i * step + step / 2, j * step + step / 2))
            except Exception:  # noqa: BLE001 - outside the calibrated view, or not on the table
                continue
            ok[j, i] = TABLE_X_MM[0] <= p[0] <= TABLE_X_MM[1] and TABLE_Y_MM[0] <= p[1] <= TABLE_Y_MM[1]
    mask = cv2.resize(ok * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0


def arm_mask(shape, polylines, radius_mm=ARM_RADIUS_MM, hand_radius_mm=HAND_RADIUS_MM):
    """Pixels covered by the arms: each polyline (board mm, base first) drawn radius_mm thick, its last two
    segments (wrist and hand) hand_radius_mm thick."""
    mask = np.zeros(shape[:2], np.uint8)
    for line in polylines:
        line = np.asarray(line, float)
        last = len(line) - 1
        for k, (a, b) in enumerate(zip(line[:-1], line[1:])):
            radius = hand_radius_mm if k >= last - 2 else radius_mm
            n = max(2, int(np.linalg.norm(b - a) / 10) + 1)
            samples = [a + f * (b - a) for f in np.linspace(0, 1, n)]
            edges = [s + np.array([radius, 0.0, 0.0]) for s in samples]
            for centre, edge in zip(tower.project(samples), tower.project(edges)):
                if centre is None:
                    continue
                r = 40 if edge is None else max(6, int(np.hypot(edge[0] - centre[0], edge[1] - centre[1])))
                cv2.circle(mask, (int(round(centre[0])), int(round(centre[1]))), r, 255, -1)
    return cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0


def _lab(image):
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 0.5               # light and shade count half: shadows move with the arms
    return lab


def _is_shade(before, after, mask):
    """True when a region only got darker or lighter with its colour balance unchanged: a shadow coming or
    going (the arms cast them), not a thing."""
    b = cv2.GaussianBlur(before, (5, 5), 0)[mask].astype(np.float32) + 1.0
    a = cv2.GaussianBlur(after, (5, 5), 0)[mask].astype(np.float32) + 1.0
    if len(b) < 20:
        return False
    lit = (b.sum(axis=1) > 60) & (a.sum(axis=1) > 60)       # colour balance means little in near-black
    if lit.mean() < 0.6:
        return False
    chroma = np.abs(b[lit] / b[lit].sum(axis=1, keepdims=True) - a[lit] / a[lit].sum(axis=1, keepdims=True)).sum(axis=1)
    ratio = np.median(a[lit].sum(axis=1) / b[lit].sum(axis=1))
    return float(np.median(chroma)) < 0.05 and (ratio < 0.85 or ratio > 1.18)


def _board(uv):
    try:
        return tower.table_point(uv)[:2]
    except Exception:  # noqa: BLE001
        return None


def _shift(before, after, box, search=100):
    """Where the before-picture patch of box now is in the after picture: (dx, dy, score) or None."""
    x0, y0, x1, y1 = box
    h, w = before.shape[:2]
    x0, y0, x1, y1 = max(0, x0 - 8), max(0, y0 - 8), min(w, x1 + 8), min(h, y1 + 8)
    patch = cv2.cvtColor(before[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    sx0, sy0 = max(0, x0 - search), max(0, y0 - search)
    sx1, sy1 = min(w, x1 + search), min(h, y1 + search)
    region = cv2.cvtColor(after[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY)
    if patch.size == 0 or region.shape[0] < patch.shape[0] or region.shape[1] < patch.shape[1] or patch.std() < 4:
        return None
    scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (mx, my) = cv2.minMaxLoc(scores)
    return sx0 + mx - x0, sy0 + my - y0, float(best)


def compare(before, after, ignore=None, *, valid=None, threshold=22.0, min_area_px=150, min_mm=10.0):
    """The regions where the table changed between two tower pictures, largest first. ignore: a pixel mask
    left out (the arms); valid: the table mask (computed if not given). Each region gives its pixel box,
    its centre on the table (board mm), its size (mm), and, when the before-picture patch is found again
    nearby, how far it moved (moved_mm, and the match score)."""
    if valid is None:
        valid = table_mask(before.shape)
    keep = valid & ~(ignore if ignore is not None else np.zeros(valid.shape, bool))
    b, a = _lab(before), _lab(after)
    a[:, :, 0] += float(np.median((b[:, :, 0] - a[:, :, 0])[keep])) if keep.any() else 0.0   # exposure drift
    diff = np.sqrt(((a - b) ** 2).sum(axis=2))
    changed = ((diff > threshold) & keep).astype(np.uint8)
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(changed)
    regions = []
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if area < min_area_px or _is_shade(before, after, (labels == k) & keep):
            continue
        centre = centroids[k]
        box = [int(x), int(y), int(x + w), int(y + h)]
        corners = [_board((x, y + h)), _board((x + w, y + h)), _board((x, y))]
        size = None
        if all(c is not None for c in corners):
            size = [round(float(np.linalg.norm(corners[1] - corners[0]))), round(float(np.linalg.norm(corners[2] - corners[0])))]
        if size is not None and max(size) < min_mm:
            continue
        where = _board(centre)
        region = dict(box_px=box, centre_px=[round(float(v)) for v in centre], area_px=int(area),
                      centre_board_mm=None if where is None else np.round(where, 1).tolist(), size_mm=size,
                      moved_mm=None)
        found = _shift(before, after, box)
        if found is not None and found[2] >= 0.72 and np.hypot(found[0], found[1]) >= 3:
            there = _board(centre + np.array(found[:2], float))
            if where is not None and there is not None:
                moved = there - where
                region.update(moved_mm=np.round(moved, 1).tolist(), moved_distance_mm=round(float(np.linalg.norm(moved)), 1),
                              shift_px=[int(found[0]), int(found[1])], match=round(found[2], 2))
        regions.append(region)
    regions.sort(key=lambda r: -r["area_px"])
    for i, region in enumerate(regions, 1):
        region["id"] = i
    return regions


def picture(before, after, regions, ignore=None, valid=None):
    """The reference and the picture now side by side, each changed region boxed and numbered, with an
    arrow for an estimated move; what was not compared is dimmed."""
    shown = []
    for image in (before, after):
        out = image.copy()
        if valid is not None or ignore is not None:
            dim = np.zeros(out.shape[:2], bool)
            if valid is not None:
                dim |= ~valid
            if ignore is not None:
                dim |= ignore
            out[dim] = (out[dim] * 0.35).astype(np.uint8)
        for r in regions:
            x0, y0, x1, y1 = r["box_px"]
            cv2.rectangle(out, (x0, y0), (x1, y1), (0, 200, 255), 2)
            cv2.putText(out, str(r["id"]), (x0 + 3, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            if r.get("shift_px") and out is not None and len(shown) == 1:
                c = tuple(int(v) for v in r["centre_px"])
                cv2.arrowedLine(out, c, (c[0] + r["shift_px"][0], c[1] + r["shift_px"][1]), (0, 255, 0), 2, tipLength=0.3)
        shown.append(out)
    cv2.putText(shown[0], "reference", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(shown[1], "now", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.hstack([shown[0], np.full((before.shape[0], 6, 3), 255, np.uint8), shown[1]])
