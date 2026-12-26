"""Standalone candidate colour-target detector for F9A offline evaluation.

Keeps the exact public contract of ``duckagent.sim_vision.detect(rgb, color)``:
- Input: RGB image array (H, W, 3) and target color ("red" or "green")
- Output: None or (bearing_x, area_ratio) where
    bearing_x in [-1.0, 1.0] = (mean_x + 0.5) * 2 / W - 1
    area_ratio in (0.0, 1.0] = component_pixels / (W * H)

Key differences from baseline ``sim_vision.detect``:
1. Illumination-tolerant colour segmentation using integer ratio + chroma margin.
2. Fast 4-connected component extraction via run-length encoding (RLE) + union-find.
3. Component-level area and geometry filtering (extent, inertia axis ratio,
   disk compactness, and solid-rectangle corner rejection) so isolated noise
   and non-spherical same-colour distractors do not pull the centroid or inflate area.
4. Explicit ambiguity rejection: when two spatially separated, similarly scored
   sphere-like candidates compete closely, return None instead of averaging them.

This module is standalone and must NOT be wired into the main control loop in F9A.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

COLORS = ("red", "green")

# Minimum visible pixel count for a reliable target component (matches F9A tiny-target spec).
MIN_COMPONENT_AREA = 16

# Colour segmentation thresholds (integer arithmetic, no float64 promotion).
MIN_PRIMARY_CHANNEL = 36
MIN_CHROMA_DIFF_OTHER = 18
MIN_CHROMA_DIFF_BLUE = 14
RATIO_OTHER_NUM = 20
RATIO_OTHER_DEN = 37  # a > 1.85 * c
RATIO_BLUE_NUM = 20
RATIO_BLUE_DEN = 31   # a > 1.55 * b

# Ambiguity rejection thresholds when >= 2 valid sphere-like components remain.
AMBIGUITY_MIN_SHAPE_SCORE = 0.68
AMBIGUITY_SCORE_RATIO = 0.88
AMBIGUITY_AREA_RATIO = 0.75
AMBIGUITY_SEPARATION_SCALE = 0.75


@dataclass(frozen=True)
class ComponentMetrics:
    area: int
    mean_x: float
    mean_y: float
    min_x: int
    max_x: int
    min_y: int
    max_y: int
    extent: float
    aspect_ratio: float
    inertia_ratio: float
    disk_compactness: float
    touch_h: bool
    touch_v: bool
    shape_score: float
    total_score: float


@dataclass(frozen=True)
class DetectionDetail:
    result: tuple[float, float] | None
    status: str  # "detected", "empty", "no_mask", "filtered_all", "ambiguous"
    num_raw_components: int
    num_valid_components: int
    selected: ComponentMetrics | None = None


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Compute binary target-colour mask without mutating input."""
    arr = rgb.astype(np.int16, copy=False)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    if color == "red":
        a, c = r, g
    else:
        a, c = g, r
    a20 = a * RATIO_OTHER_NUM
    return (
        (a >= MIN_PRIMARY_CHANNEL)
        & ((a - c) >= MIN_CHROMA_DIFF_OTHER)
        & ((a - b) >= MIN_CHROMA_DIFF_BLUE)
        & (a20 > c * RATIO_OTHER_DEN)
        & (a20 > b * RATIO_BLUE_DEN)
    )


def _extract_components_rle(mask: np.ndarray) -> list[tuple[int, int, int, int, int, int, int, int, int, int]]:
    """Extract 4-connected components using scanline RLE + union-find.

    Returns a list of tuples per component:
        (area, sum_x, sum_y, sum_x2, sum_y2, sum_xy, min_x, max_x, min_y, max_y)
    """
    h, w = mask.shape
    padded = np.zeros((h, w + 2), dtype=np.bool_)
    padded[:, 1:-1] = mask
    # Because every row starts and ends with False, transitions occur in strict
    # (start, end) pairs within each row, cutting full-frame scans in half.
    edge_rows, edge_xs = np.nonzero(padded[:, 1:] != padded[:, :-1])
    if edge_rows.size == 0:
        return []

    run_rows = edge_rows[0::2]
    run_x0 = edge_xs[0::2]
    run_x1 = edge_xs[1::2]
    n_runs = int(run_rows.size)

    rows_list = run_rows.tolist()
    x0_list = run_x0.tolist()
    x1_list = run_x1.tolist()

    parent = list(range(n_runs))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Group runs by row via linear scan (rows_list is sorted).
    prev_row = -2
    prev_start = 0
    prev_end = 0
    idx = 0
    while idx < n_runs:
        cur_row = rows_list[idx]
        cur_start = idx
        idx += 1
        while idx < n_runs and rows_list[idx] == cur_row:
            idx += 1
        cur_end = idx

        if cur_row == prev_row + 1:
            p = prev_start
            c = cur_start
            while p < prev_end and c < cur_end:
                px0 = x0_list[p]
                px1 = x1_list[p]
                cx0 = x0_list[c]
                cx1 = x1_list[c]
                # 4-connectivity overlap between [px0, px1) and [cx0, cx1)
                if cx0 < px1 and px0 < cx1:
                    union(p, c)
                if px1 < cx1:
                    p += 1
                else:
                    c += 1

        prev_row = cur_row
        prev_start = cur_start
        prev_end = cur_end

    # Accumulate exact moments and bounding boxes per component root.
    # [area, sum_x, sum_y, sum_x2, sum_y2, sum_xy, min_x, max_x, min_y, max_y]
    comps: dict[int, list[int]] = {}
    for i in range(n_runs):
        root = find(i)
        y = rows_list[i]
        x0 = x0_list[i]
        x1 = x1_list[i]
        length = x1 - x0
        # sum_{x=x0}^{x1-1} x
        sx = (x0 + x1 - 1) * length // 2
        sy = y * length
        # sum_{x=x0}^{x1-1} x^2
        a_end = x1 - 1
        b_prev = x0 - 1
        s2_end = a_end * (a_end + 1) * (2 * a_end + 1) // 6
        s2_prev = b_prev * (b_prev + 1) * (2 * b_prev + 1) // 6 if b_prev > 0 else 0
        sx2 = s2_end - s2_prev
        sy2 = y * y * length
        sxy = y * sx

        acc = comps.get(root)
        if acc is None:
            comps[root] = [length, sx, sy, sx2, sy2, sxy, x0, x1 - 1, y, y]
        else:
            acc[0] += length
            acc[1] += sx
            acc[2] += sy
            acc[3] += sx2
            acc[4] += sy2
            acc[5] += sxy
            if x0 < acc[6]:
                acc[6] = x0
            if x1 - 1 > acc[7]:
                acc[7] = x1 - 1
            if y < acc[8]:
                acc[8] = y
            if y > acc[9]:
                acc[9] = y

    return [tuple(v) for v in comps.values()]


def _corner_fills(
    mask: np.ndarray,
    min_x: int,
    max_x: int,
    min_y: int,
    max_y: int,
) -> tuple[float, float, float, float]:
    """Return fill ratios of the four corner sub-boxes (TL, TR, BL, BR)."""
    w_bb = max_x - min_x + 1
    h_bb = max_y - min_y + 1
    kx = max(2, int(round(0.18 * w_bb)))
    ky = max(2, int(round(0.18 * h_bb)))
    denom = float(kx * ky)
    tl = float(mask[min_y : min_y + ky, min_x : min_x + kx].sum()) / denom
    tr = float(mask[min_y : min_y + ky, max_x - kx + 1 : max_x + 1].sum()) / denom
    bl = float(mask[max_y - ky + 1 : max_y + 1, min_x : min_x + kx].sum()) / denom
    br = float(mask[max_y - ky + 1 : max_y + 1, max_x - kx + 1 : max_x + 1].sum()) / denom
    return tl, tr, bl, br


def _evaluate_component(
    stats: tuple[int, int, int, int, int, int, int, int, int, int],
    mask: np.ndarray,
    h: int,
    w: int,
) -> ComponentMetrics | None:
    """Filter and score one connected component as a sphere-like target."""
    area, sx, sy, sx2, sy2, sxy, min_x, max_x, min_y, max_y = stats
    if area < MIN_COMPONENT_AREA:
        return None

    w_bb = max_x - min_x + 1
    h_bb = max_y - min_y + 1
    extent = area / float(w_bb * h_bb)
    aspect_ratio = max(w_bb, h_bb) / float(min(w_bb, h_bb))

    mean_x = sx / float(area)
    mean_y = sy / float(area)

    # Central second moments with discrete pixel variance correction (+ area / 12).
    pixel_var = area / 12.0
    mu20 = max(0.0, sx2 - area * mean_x * mean_x) + pixel_var
    mu02 = max(0.0, sy2 - area * mean_y * mean_y) + pixel_var
    mu11 = sxy - area * mean_x * mean_y

    trace = mu20 + mu02
    diff = math.hypot(mu20 - mu02, 2.0 * mu11)
    lam1 = 0.5 * (trace + diff)
    lam2 = max(0.5 * (trace - diff), 1e-9)
    inertia_ratio = math.sqrt(lam1 / lam2)

    # Normalized first Hu invariant relative to a solid disk (disk = 1.0).
    disk_compactness = (area * area) / (2.0 * math.pi * max(trace, 1e-9))

    touch_left = min_x == 0
    touch_right = max_x == w - 1
    touch_top = min_y == 0
    touch_bottom = max_y == h - 1
    touch_h = touch_left or touch_right
    touch_v = touch_top or touch_bottom
    touch_edge = touch_h or touch_v

    if not touch_edge:
        # Non-border component: could be intact sphere or partially occluded sphere.
        if inertia_ratio > 2.65:
            return None
        if aspect_ratio > 2.75:
            return None
        if disk_compactness < 0.52:
            return None
        # Solid disk (pi/4 ~= 0.785) and single-line circular caps (>= 2/3 ~= 0.667)
        # stay well above 0.58, while triangles/diamonds (~0.50) and L/hollow shapes fall below.
        if extent < 0.58:
            return None

        corner_penalty = 1.0
        if w_bb >= 9 and h_bb >= 9:
            corners = _corner_fills(mask, min_x, max_x, min_y, max_y)
            full_corners = sum(c >= 0.65 for c in corners)
            mean_corner = sum(corners) * 0.25
            # Axis-aligned solid square / rectangle fills >= 3 corners and has high extent.
            if extent >= 0.89 and (full_corners >= 3 or mean_corner >= 0.68):
                return None
            if extent >= 0.86 and full_corners >= 3:
                return None
            if full_corners >= 3:
                corner_penalty = 0.55
            elif mean_corner > 0.45 and extent > 0.86:
                corner_penalty = 0.72

        extent_score = math.exp(-((extent - 0.785) / 0.16) ** 2)
        compact_score = min(1.0, disk_compactness / 0.92)
        inertia_score = 1.0 / (1.0 + 0.60 * max(0.0, inertia_ratio - 1.12))
        shape_score = (0.40 * compact_score + 0.35 * extent_score + 0.25 * inertia_score) * corner_penalty
    else:
        # Border-cropped component: allow crescent/cap elongated along the touched edge.
        if touch_h and not touch_v:
            max_ar = 5.2 if h_bb >= w_bb else 2.4
            max_ir = 4.6 if h_bb >= w_bb else 2.4
        elif touch_v and not touch_h:
            max_ar = 5.2 if w_bb >= h_bb else 2.4
            max_ir = 4.6 if w_bb >= h_bb else 2.4
        else:
            max_ar = 3.2
            max_ir = 3.0

        if aspect_ratio > max_ar or inertia_ratio > max_ir:
            return None
        if disk_compactness < 0.42:
            return None
        if extent < 0.56:
            return None

        corner_penalty = 1.0
        if w_bb >= 9 and h_bb >= 9:
            tl, tr, bl, br = _corner_fills(mask, min_x, max_x, min_y, max_y)
            # Check inner (non-border) corners to reject border-touching solid rectangles.
            inner_corners = []
            if not (touch_top or touch_left):
                inner_corners.append(tl)
            if not (touch_top or touch_right):
                inner_corners.append(tr)
            if not (touch_bottom or touch_left):
                inner_corners.append(bl)
            if not (touch_bottom or touch_right):
                inner_corners.append(br)
            if inner_corners and extent >= 0.90 and all(c >= 0.70 for c in inner_corners):
                return None
            if inner_corners and extent >= 0.88 and (sum(inner_corners) / len(inner_corners)) >= 0.65:
                corner_penalty = 0.65

        extent_score = math.exp(-((extent - 0.73) / 0.18) ** 2)
        compact_score = min(1.0, disk_compactness / 0.78)
        shape_score = (0.50 * extent_score + 0.50 * compact_score) * corner_penalty

    # Reject clearly non-spherical marginal remnants.
    if shape_score < 0.35:
        return None

    total_score = shape_score * (area ** 0.35)
    return ComponentMetrics(
        area=area,
        mean_x=mean_x,
        mean_y=mean_y,
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
        extent=extent,
        aspect_ratio=aspect_ratio,
        inertia_ratio=inertia_ratio,
        disk_compactness=disk_compactness,
        touch_h=touch_h,
        touch_v=touch_v,
        shape_score=shape_score,
        total_score=total_score,
    )


def detect_detail(rgb: np.ndarray, color: str) -> DetectionDetail:
    """Run candidate detection and return both public result and diagnostic status."""
    if color not in COLORS:
        raise ValueError("unsupported target")

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return DetectionDetail(None, "empty", 0, 0, None)

    mask = _color_mask(arr, color)
    raw_comps = _extract_components_rle(mask)
    if not raw_comps:
        return DetectionDetail(None, "no_mask", 0, 0, None)

    valid: list[ComponentMetrics] = []
    for stats in raw_comps:
        comp = _evaluate_component(stats, mask, h, w)
        if comp is not None:
            valid.append(comp)

    if not valid:
        return DetectionDetail(None, "filtered_all", len(raw_comps), 0, None)

    # Deterministic tie-breaking: score desc, area desc, shape_score desc, x asc.
    valid.sort(key=lambda c: (-c.total_score, -c.area, -c.shape_score, c.mean_x))

    if len(valid) >= 2:
        c1, c2 = valid[0], valid[1]
        sep = math.hypot(c1.mean_x - c2.mean_x, c1.mean_y - c2.mean_y)
        scale = math.sqrt(c1.area) + math.sqrt(c2.area)
        area_ratio_12 = min(c1.area, c2.area) / float(max(c1.area, c2.area))
        score_ratio_12 = c2.total_score / max(c1.total_score, 1e-9)
        if (
            c1.shape_score >= AMBIGUITY_MIN_SHAPE_SCORE
            and c2.shape_score >= AMBIGUITY_MIN_SHAPE_SCORE
            and sep > AMBIGUITY_SEPARATION_SCALE * scale
            and score_ratio_12 >= AMBIGUITY_SCORE_RATIO
            and area_ratio_12 >= AMBIGUITY_AREA_RATIO
        ):
            return DetectionDetail(None, "ambiguous", len(raw_comps), len(valid), None)

    best = valid[0]
    bearing_x = float((best.mean_x + 0.5) * 2.0 / w - 1.0)
    bearing_x = float(min(1.0, max(-1.0, bearing_x)))
    area_ratio = float(best.area / float(w * h))
    return DetectionDetail((bearing_x, area_ratio), "detected", len(raw_comps), len(valid), best)


def detect(rgb: np.ndarray, color: str) -> tuple[float, float] | None:
    """Detect target colour sphere in RGB image.

    Returns ``None`` or ``(bearing_x, area_ratio)`` matching ``sim_vision.detect``.
    """
    return detect_detail(rgb, color).result
