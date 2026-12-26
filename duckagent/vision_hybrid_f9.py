"""Standalone conservative visual fusion detector for F9C.

Preserves the exact public contract of ``duckagent.sim_vision.detect(rgb, color)``:
- Input: RGB image array (H, W, 3) and target color ("red" or "green")
- Output: None or (bearing_x, area_ratio) where
    bearing_x in [-1.0, 1.0] = (mean_x + 0.5) * 2 / W - 1
    area_ratio in (0.0, 1.0] = component_pixels / (W * H)

Design principles (strictly per-frame, stateless, zero scene/frame/truth cues):
1. Both frozen detectors (``duckagent.sim_vision.detect`` and
   ``duckagent.vision_candidate.detect``) remain completely untouched.
2. First compute the exact baseline colour mask
   ``(a > 65) & (a > c * 2) & (a * 10 > b * 17)`` (proven integer-exact
   equivalent of ``(a > 65) & (a > c * 2) & (a > b * 1.7)`` for all uint8
   pixel values) and extract its 4-connected components via RLE.
3. Conservative gating:
   - Clean empty frame (baseline mask empty and candidate mask < 16 px):
     reuse baseline ``None`` without switching.
   - Clean single reliable connected component (exactly 1 component in baseline
     mask passing ``vision_candidate``'s area >= 16 and sphere geometry checks):
     reuse exact baseline output (bit-for-bit identical to ``sim_vision.detect``)
     with zero switching and zero edge-pixel drift.
   - Triggered filtering (``switched=True``) ONLY when per-frame image evidence
     shows separated noise / multiple components, a non-spherical or tiny single
     component, ambiguity, or low-light pixels missed by the baseline mask:
     * For multiple baseline components, filter baseline components with
       ``vision_candidate``'s frozen geometry and ambiguity rules first so
       surviving clean target spheres keep baseline segmentation without
       mask-switch jitter.
     * If ambiguity is detected, explicitly reject and return ``None``.
     * If no valid sphere survives in the baseline mask (e.g. non-sphere
       distractor alone, tiny remnant, or dark-illumination drop-out), delegate
       to frozen ``vision_candidate.detect_detail``.
4. This module is standalone and must NOT replace the production default in
   ``sim_vision.py`` or ``sim_nav.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from duckagent.vision_candidate import (
    AMBIGUITY_AREA_RATIO,
    AMBIGUITY_MIN_SHAPE_SCORE,
    AMBIGUITY_SCORE_RATIO,
    AMBIGUITY_SEPARATION_SCALE,
    COLORS,
    MIN_COMPONENT_AREA,
    ComponentMetrics,
    _color_mask as _candidate_color_mask,
    _evaluate_component,
    _extract_components_rle,
    detect_detail as _candidate_detect_detail,
)


@dataclass(frozen=True)
class HybridDetectionDetail:
    result: tuple[float, float] | None
    mode: str
    switched: bool
    trigger_reason: str
    status: str  # "detected", "empty", "no_mask", "filtered_all", "ambiguous"
    num_base_components: int
    num_valid_components: int
    selected: ComponentMetrics | None = None


def _baseline_color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Compute exact baseline binary mask without mutating input.

    For all uint8 inputs (0..255), ``a * 10 > b * 17`` is mathematically
    identical to ``a > b * 1.7`` while avoiding float64 array allocation.
    """
    arr = rgb.astype(np.int16, copy=False)
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    if color == "red":
        a, c = r, g
    else:
        a, c = g, r
    return (a > 65) & (a > c * 2) & (a * 10 > b * 17)


def _select_valid_component(
    valid: list[ComponentMetrics],
    w: int,
    h: int,
) -> tuple[tuple[float, float] | None, str, ComponentMetrics | None]:
    """Apply frozen candidate ranking and ambiguity rejection to valid components."""
    if not valid:
        return None, "filtered_all", None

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
            return None, "ambiguous", None

    best = valid[0]
    bearing_x = float((best.mean_x + 0.5) * 2.0 / w - 1.0)
    bearing_x = float(min(1.0, max(-1.0, bearing_x)))
    area_ratio = float(best.area / float(w * h))
    return (bearing_x, area_ratio), "detected", best


def detect_detail(rgb: np.ndarray, color: str) -> HybridDetectionDetail:
    """Run conservative fusion detection and return result plus routing diagnostics."""
    if color not in COLORS:
        raise ValueError("unsupported target")

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return HybridDetectionDetail(
            result=None,
            mode="baseline_reuse",
            switched=False,
            trigger_reason="empty_image",
            status="empty",
            num_base_components=0,
            num_valid_components=0,
            selected=None,
        )

    bmask = _baseline_color_mask(arr, color)
    if not bmask.any():
        cmask = _candidate_color_mask(arr, color)
        if int(cmask.sum()) < MIN_COMPONENT_AREA:
            return HybridDetectionDetail(
                result=None,
                mode="baseline_reuse",
                switched=False,
                trigger_reason="clean_empty",
                status="no_mask",
                num_base_components=0,
                num_valid_components=0,
                selected=None,
            )
        cdet = _candidate_detect_detail(arr, color)
        return HybridDetectionDetail(
            result=cdet.result,
            mode="candidate_low_light_fallback",
            switched=True,
            trigger_reason="low_light_candidate_pixels",
            status=cdet.status,
            num_base_components=0,
            num_valid_components=cdet.num_valid_components,
            selected=cdet.selected,
        )

    bcomps = _extract_components_rle(bmask)
    n_base = len(bcomps)

    if n_base == 1:
        stats0 = bcomps[0]
        comp0 = _evaluate_component(stats0, bmask, h, w)
        if comp0 is not None:
            area, sx = stats0[0], stats0[1]
            # Exact IEEE-754 equivalent of sim_vision.detect(arr, color)
            # because all baseline mask pixels belong to this single component.
            bearing_x = float((sx / float(area) + 0.5) * 2.0 / w - 1.0)
            area_ratio = float(area / float(w * h))
            return HybridDetectionDetail(
                result=(bearing_x, area_ratio),
                mode="baseline_reuse",
                switched=False,
                trigger_reason="clean_single_component",
                status="detected",
                num_base_components=1,
                num_valid_components=1,
                selected=comp0,
            )
        trigger = (
            "tiny_single_component"
            if stats0[0] < MIN_COMPONENT_AREA
            else "non_sphere_single_component"
        )
        cdet = _candidate_detect_detail(arr, color)
        return HybridDetectionDetail(
            result=cdet.result,
            mode="filtered_fallback",
            switched=True,
            trigger_reason=trigger,
            status=cdet.status,
            num_base_components=1,
            num_valid_components=cdet.num_valid_components,
            selected=cdet.selected,
        )

    # n_base >= 2: separated components (noise, distractor, ambiguity, or split).
    valid: list[ComponentMetrics] = []
    for stats in bcomps:
        comp = _evaluate_component(stats, bmask, h, w)
        if comp is not None:
            valid.append(comp)

    if valid:
        res, sel_status, best = _select_valid_component(valid, w, h)
        if sel_status == "ambiguous":
            return HybridDetectionDetail(
                result=None,
                mode="filtered_ambiguity_reject",
                switched=True,
                trigger_reason="multi_component_ambiguous",
                status="ambiguous",
                num_base_components=n_base,
                num_valid_components=len(valid),
                selected=None,
            )
        return HybridDetectionDetail(
            result=res,
            mode="filtered_baseline_components",
            switched=True,
            trigger_reason="multi_component_separated",
            status="detected",
            num_base_components=n_base,
            num_valid_components=len(valid),
            selected=best,
        )

    cdet = _candidate_detect_detail(arr, color)
    return HybridDetectionDetail(
        result=cdet.result,
        mode="filtered_fallback",
        switched=True,
        trigger_reason="multi_component_all_rejected_base",
        status=cdet.status,
        num_base_components=n_base,
        num_valid_components=cdet.num_valid_components,
        selected=cdet.selected,
    )


def detect(rgb: np.ndarray, color: str) -> tuple[float, float] | None:
    """Detect target colour sphere via conservative baseline/filtered fusion.

    Returns ``None`` or ``(bearing_x, area_ratio)`` matching ``sim_vision.detect``.
    """
    return detect_detail(rgb, color).result
