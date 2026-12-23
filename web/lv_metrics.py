"""Shared LV geometry, Area-Length volume, EF (%), ESC 2021 report, and visualization utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    from scipy import ndimage as ndi
except ImportError:  # pragma: no cover
    ndi = None


@dataclass
class LVFrameMetrics:
    lv_pixels: int
    area_cm2: float
    length_cm: float
    volume_ml: float
    apex_yx: Optional[Tuple[float, float]]
    base_yx: Optional[Tuple[float, float]]
    base_method: str  # "lv_la_interface" | "bottom_fallback" | "empty"
    has_la: bool
    spacing_yx_mm: Tuple[float, float]
    disk_diameters_cm: Tuple[float, ...] = ()
    disk_chords_yx: Tuple[Tuple[Tuple[float, float], Tuple[float, float]], ...] = ()


@dataclass
class EFResult:
    ed: LVFrameMetrics
    es: LVFrameMetrics
    ef_percent: float
    grade: str
    report: str


@dataclass
class BiplaneEFResult:
    ef_4ch: EFResult
    ef_2ch: EFResult
    edv_ml: float          # Biplane Simpson (20-disk) EDV
    esv_ml: float          # Biplane Simpson (20-disk) ESV
    ef_percent: float      # Biplane Simpson (20-disk) EF (%)
    grade: str
    report: str
    al_edv_ml: float = 0.0      # Reference: Biplane Area-Length EDV
    al_esv_ml: float = 0.0      # Reference: Biplane Area-Length ESV
    al_ef_percent: float = 0.0  # Reference: Biplane Area-Length EF (%)
    n_disks: int = 20


def classify_ef_esc2021(ef: float) -> str:
    """2021 ESC heart failure guidelines LVEF classification."""
    if ef >= 50.0:
        return "정상 범위"
    if ef > 40.0:
        return "경도 저하"
    return "저하"


def format_ef_report(ef: float) -> str:
    """Format one-line clinical summary per GEMINI.md spec."""
    grade = classify_ef_esc2021(ef)
    return f"좌심실 박출률 {ef:.0f}% - {grade}"


def _largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Return the largest connected component of a 2D boolean mask."""
    if not np.any(binary_mask):
        return binary_mask
    if ndi is None:
        return binary_mask
    labeled, num_features = ndi.label(binary_mask)
    if num_features <= 1:
        return binary_mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_label = int(np.argmax(counts))
    return labeled == largest_label


def _binary_dilate_2d(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    """2D binary dilation using scipy if available, else pure NumPy fallback."""
    if ndi is not None:
        struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
        return ndi.binary_dilation(mask, structure=struct)
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def postprocess_lv_segmentation(seg_2d: np.ndarray) -> np.ndarray:
    """Anatomical single-LV post-processing for 2D cardiac ultrasound (0=BG, 1=LV, 2=MYO, 3=LA).

    Removes deep-field sliding-window false-positive islands (e.g. wide-FOV images) by
    selecting the single LV connected component with the highest anatomical validity score
    (MYO/LA adjacency + upper/central probe-side sector position), filling internal LV holes,
    and pruning detached phantom MYO/LA islands far from the selected LV.
    """
    out = np.asarray(seg_2d, dtype=np.uint8).copy()
    lv_mask = out == 1
    if not np.any(lv_mask) or ndi is None:
        return out

    labeled_lv, n_lv = ndi.label(lv_mask)
    h = out.shape[0]

    if n_lv == 1:
        best_lv = lv_mask
    else:
        myo_mask = out == 2
        la_mask = out == 3
        w = out.shape[1]
        best_score = -1.0
        best_label = 1
        for cid in range(1, n_lv + 1):
            comp = labeled_lv == cid
            area = int(np.count_nonzero(comp))
            if area == 0:
                continue
            ys, xs = np.nonzero(comp)
            y_frac = float(np.mean(ys)) / max(1, h)
            x_frac = float(np.mean(xs)) / max(1, w)
            ring = _binary_dilate_2d(comp, radius=1) & (~comp)
            perim = max(1, int(np.count_nonzero(ring)))
            myo_adj = int(np.count_nonzero(ring & myo_mask))
            la_adj = int(np.count_nonzero(ring & la_mask))

            # True LV cavity is ~90-100% enclosed by MYO + LA, centered horizontally, and upper/mid sector
            enclosure = (myo_adj + la_adj) / perim
            myo_ratio = myo_adj / perim
            has_la = 1.25 if la_adj >= 5 else 0.75
            pos_y = max(0.15, 1.25 - y_frac)
            pos_x = max(0.30, 1.15 - 1.5 * abs(x_frac - 0.52))
            score = area * ((0.25 + enclosure) ** 2) * (0.30 + myo_ratio) * has_la * pos_y * pos_x
            if score > best_score:
                best_score = score
                best_label = cid
        best_lv = labeled_lv == best_label

    # Fill tiny internal holes inside LV cavity
    best_lv = ndi.binary_fill_holes(best_lv)

    # Rebuild cleaned 3-class mask: keep only MYO/LA components touching best_lv (if multiple)
    cleaned = np.zeros_like(out)
    lv_vicinity = _binary_dilate_2d(best_lv, radius=3)

    for cls_id in (2, 3):
        cls_mask = out == cls_id
        if not np.any(cls_mask):
            continue
        lbl_c, n_c = ndi.label(cls_mask)
        if n_c == 1:
            cleaned[cls_mask] = cls_id
        else:
            kept = np.zeros_like(cls_mask)
            for cid in range(1, n_c + 1):
                comp = lbl_c == cid
                if np.any(comp & lv_vicinity):
                    kept |= comp
            if not np.any(kept):
                kept = _largest_component(cls_mask)
            cleaned[kept] = cls_id

    cleaned[best_lv] = 1
    return cleaned


def compute_lv_frame_metrics(
    seg_2d: np.ndarray,
    spacing_yx_mm: Tuple[float, float],
    use_largest_cc: bool = True,
) -> LVFrameMetrics:
    """Compute LV area (cm^2), long axis L (cm), and single-plane Area-Length volume (mL).

    Args:
        seg_2d: 2D integer label array with shape (H, W), where row 0 is probe/apex (top)
                and row H-1 is bottom (LA side). Labels: 0=BG, 1=LV, 2=MYO, 3=LA.
        spacing_yx_mm: (sy_mm, sx_mm) physical pixel spacing in millimeters.
        use_largest_cc: Whether to isolate the largest LV connected component for L estimation.
    """
    sy_mm, sx_mm = float(spacing_yx_mm[0]), float(spacing_yx_mm[1])
    lv_raw = seg_2d == 1
    la_mask = seg_2d == 3
    has_la = bool(np.any(la_mask))

    lv_pixels = int(np.count_nonzero(lv_raw))
    if lv_pixels == 0:
        return LVFrameMetrics(
            lv_pixels=0,
            area_cm2=0.0,
            length_cm=0.0,
            volume_ml=0.0,
            apex_yx=None,
            base_yx=None,
            base_method="empty",
            has_la=has_la,
            spacing_yx_mm=(sy_mm, sx_mm),
        )

    lv_geom = _largest_component(lv_raw) if use_largest_cc else lv_raw
    area_mm2 = lv_pixels * (sy_mm * sx_mm)
    area_cm2 = area_mm2 / 100.0

    # 1. Mitral annulus midpoint (base): prefer LV(1) & LA(3) interface
    base_yx: Optional[Tuple[float, float]] = None
    base_method = "bottom_fallback"

    if has_la:
        la_geom = _largest_component(la_mask) if use_largest_cc else la_mask
        # Find LV pixels immediately adjacent to LA
        interface = lv_geom & _binary_dilate_2d(la_geom, radius=2)
        if np.count_nonzero(interface) < 5:
            interface = lv_geom & _binary_dilate_2d(la_geom, radius=4)
        if np.count_nonzero(interface) >= 3:
            iy, ix = np.nonzero(interface)
            base_yx = (float(np.mean(iy)), float(np.mean(ix)))
            base_method = "lv_la_interface"

    ys, xs = np.nonzero(lv_geom)

    if base_yx is None:
        # Fallback: bottom center of LV (bottom 5% of LV vertical span)
        y_min, y_max = int(ys.min()), int(ys.max())
        band = max(2, int(round(0.05 * (y_max - y_min))))
        bottom_sel = ys >= (y_max - band)
        base_yx = (float(np.mean(ys[bottom_sel])), float(np.mean(xs[bottom_sel])))
        base_method = "bottom_fallback"

    # 2. Apex: LV pixel furthest in physical distance from mitral annulus midpoint
    #    (prefer points toward the apex side, y <= base_y, to handle any LV tilt naturally)
    by, bx = base_yx
    above_sel = ys <= by
    cand_y = ys[above_sel] if np.any(above_sel) else ys
    cand_x = xs[above_sel] if np.any(above_sel) else xs

    dy_mm = (cand_y.astype(np.float64) - by) * sy_mm
    dx_mm = (cand_x.astype(np.float64) - bx) * sx_mm
    dists_mm = np.hypot(dy_mm, dx_mm)

    max_idx = int(np.argmax(dists_mm))
    apex_yx = (float(cand_y[max_idx]), float(cand_x[max_idx]))
    length_mm = float(dists_mm[max_idx])
    length_cm = length_mm / 10.0

    # 3. Single-plane Area-Length volume: V = 8 * A^2 / (3 * pi * L)
    if length_cm > 1e-6:
        volume_ml = (8.0 * (area_cm2 ** 2)) / (3.0 * math.pi * length_cm)
    else:
        volume_ml = 0.0

    # 4. 20-Disk perpendicular chords along long axis (for Biplane Modified Simpson's Method)
    n_disks = 20
    disk_diameters: list[float] = []
    disk_chords: list[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if length_mm > 1e-6:
        ay, ax = apex_yx
        uy = ((ay - by) * sy_mm) / length_mm
        ux = ((ax - bx) * sx_mm) / length_mm
        py, px = -ux, uy  # perpendicular unit vector in physical mm

        all_dy_mm = (ys.astype(np.float64) - by) * sy_mm
        all_dx_mm = (xs.astype(np.float64) - bx) * sx_mm
        t_mm = all_dy_mm * uy + all_dx_mm * ux
        d_mm = all_dy_mm * py + all_dx_mm * px

        valid_t = (t_mm >= 0.0) & (t_mm <= length_mm)
        t_v = t_mm[valid_t]
        d_v = d_mm[valid_t]
        bin_idx = np.clip(((t_v / length_mm) * n_disks).astype(np.int32), 0, n_disks - 1)

        for i in range(n_disks):
            sel = bin_idx == i
            if np.count_nonzero(sel) >= 2:
                d_min = float(np.min(d_v[sel]))
                d_max = float(np.max(d_v[sel]))
                disk_diameters.append((d_max - d_min) / 10.0)
                t_mid = ((i + 0.5) / n_disks) * length_mm
                y1 = by + (t_mid * uy + d_min * py) / sy_mm
                x1 = bx + (t_mid * ux + d_min * px) / sx_mm
                y2 = by + (t_mid * uy + d_max * py) / sy_mm
                x2 = bx + (t_mid * ux + d_max * px) / sx_mm
                disk_chords.append(((y1, x1), (y2, x2)))
            else:
                disk_diameters.append(0.0)

    return LVFrameMetrics(
        lv_pixels=lv_pixels,
        area_cm2=area_cm2,
        length_cm=length_cm,
        volume_ml=volume_ml,
        apex_yx=apex_yx,
        base_yx=base_yx,
        base_method=base_method,
        has_la=has_la,
        spacing_yx_mm=(sy_mm, sx_mm),
        disk_diameters_cm=tuple(disk_diameters),
        disk_chords_yx=tuple(disk_chords),
    )


def compute_ef(ed_metrics: LVFrameMetrics, es_metrics: LVFrameMetrics) -> EFResult:
    """Compute Ejection Fraction (%) and 2021 ESC guideline report from ED and ES metrics."""
    if ed_metrics.volume_ml > 1e-6:
        ef = ((ed_metrics.volume_ml - es_metrics.volume_ml) / ed_metrics.volume_ml) * 100.0
    else:
        ef = 0.0
    grade = classify_ef_esc2021(ef)
    report = format_ef_report(ef)
    return EFResult(
        ed=ed_metrics,
        es=es_metrics,
        ef_percent=ef,
        grade=grade,
        report=report,
    )


def compute_biplane_ef(
    m_4ch_ed: LVFrameMetrics,
    m_4ch_es: LVFrameMetrics,
    m_2ch_ed: LVFrameMetrics,
    m_2ch_es: LVFrameMetrics,
) -> BiplaneEFResult:
    """Compute ASE/EACVI Biplane Modified Simpson's Method (20-Disk) volume & EF.

    Primary Formula (Biplane Simpson 20-Disk):
        V_simpson = (pi / 4) * sum_{i=1..20} (a_i * b_i * h),  h = mean(L_4CH, L_2CH) / 20

    Also computes Biplane Area-Length volume & EF as reference.
    """
    ef_4ch = compute_ef(m_4ch_ed, m_4ch_es)
    ef_2ch = compute_ef(m_2ch_ed, m_2ch_es)

    # 1. Biplane Area-Length (reference)
    l_ed_min = min(m_4ch_ed.length_cm, m_2ch_ed.length_cm)
    l_es_min = min(m_4ch_es.length_cm, m_2ch_es.length_cm)
    al_edv = (8.0 * m_4ch_ed.area_cm2 * m_2ch_ed.area_cm2) / (3.0 * math.pi * l_ed_min) if l_ed_min > 1e-6 else 0.0
    al_esv = (8.0 * m_4ch_es.area_cm2 * m_2ch_es.area_cm2) / (3.0 * math.pi * l_es_min) if l_es_min > 1e-6 else 0.0
    al_ef = ((al_edv - al_esv) / al_edv) * 100.0 if al_edv > 1e-6 else 0.0

    # 2. Biplane Modified Simpson's Method (20 elliptical disks)
    d4_ed, d2_ed = m_4ch_ed.disk_diameters_cm, m_2ch_ed.disk_diameters_cm
    d4_es, d2_es = m_4ch_es.disk_diameters_cm, m_2ch_es.disk_diameters_cm

    if d4_ed and d2_ed and len(d4_ed) == len(d2_ed) and d4_es and d2_es and len(d4_es) == len(d2_es):
        n_disks = len(d4_ed)
        h_ed = (0.5 * (m_4ch_ed.length_cm + m_2ch_ed.length_cm)) / n_disks
        h_es = (0.5 * (m_4ch_es.length_cm + m_2ch_es.length_cm)) / n_disks
        edv = (math.pi / 4.0) * sum(a * b * h_ed for a, b in zip(d4_ed, d2_ed))
        esv = (math.pi / 4.0) * sum(a * b * h_es for a, b in zip(d4_es, d2_es))
    else:
        n_disks = 20
        edv, esv = al_edv, al_esv

    ef = ((edv - esv) / edv) * 100.0 if edv > 1e-6 else 0.0
    grade = classify_ef_esc2021(ef)
    report = format_ef_report(ef)

    return BiplaneEFResult(
        ef_4ch=ef_4ch,
        ef_2ch=ef_2ch,
        edv_ml=edv,
        esv_ml=esv,
        ef_percent=ef,
        grade=grade,
        report=report,
        al_edv_ml=al_edv,
        al_esv_ml=al_esv,
        al_ef_percent=al_ef,
        n_disks=n_disks,
    )


def compute_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary Dice similarity coefficient."""
    pred_b = pred_mask.astype(bool)
    gt_b = gt_mask.astype(bool)
    inter = int(np.count_nonzero(pred_b & gt_b))
    denom = int(np.count_nonzero(pred_b)) + int(np.count_nonzero(gt_b))
    if denom == 0:
        return 1.0
    return (2.0 * inter) / denom


def nifti_slice_to_display(arr_xy: np.ndarray) -> np.ndarray:
    """Convert CAMUS nibabel 2D array (W, H) to standard display orientation (H, W).

    In CAMUS NIfTI files, axis 0 is horizontal width (X) and axis 1 is vertical depth (Y,
    0=probe/apex at top, H-1=LA at bottom). Transposing puts Y on rows and X on columns.
    """
    return np.asarray(arr_xy).T


def spacing_xy_to_yx(zooms_xy: Tuple[float, float]) -> Tuple[float, float]:
    """Convert nibabel zooms (sx_mm, sy_mm) to display-space (sy_mm, sx_mm)."""
    return (float(zooms_xy[1]), float(zooms_xy[0]))


def render_overlay_rgb(
    img_2d: np.ndarray,
    seg_2d: np.ndarray,
    alpha: float = 0.42,
    lv_only: bool = False,
    show_contour: bool = True,
    contour_only: bool = False,
    contour_width: int = 2,
) -> np.ndarray:
    """Render an RGB uint8 overlay image (H, W, 3) of ultrasound + segmentation mask.

    Colors:
        1 (LV):  Red/Coral   (255, 75, 75)
        2 (MYO): Green/Mint  (50, 205, 110)
        3 (LA):  Blue/Cyan   (65, 155, 255)
    """
    img = np.asarray(img_2d, dtype=np.float32)
    p_lo, p_hi = np.percentile(img, [1, 99.5]) if img.size > 0 else (0.0, 1.0)
    if p_hi <= p_lo:
        p_lo, p_hi = float(img.min()), float(img.max())
    if p_hi > p_lo:
        norm = np.clip((img - p_lo) / (p_hi - p_lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(img, dtype=np.float32)

    rgb = np.stack([norm, norm, norm], axis=-1)

    palette = {
        1: np.array([1.0, 0.28, 0.28], dtype=np.float32),   # LV
        2: np.array([0.20, 0.82, 0.45], dtype=np.float32),  # MYO
        3: np.array([0.25, 0.62, 1.0], dtype=np.float32),   # LA
    }
    labels_to_draw = [1] if lv_only else [2, 3, 1]
    radius = max(1, int(contour_width))

    for lbl in labels_to_draw:
        m = seg_2d == lbl
        if not np.any(m):
            continue
        col = palette[lbl]

        if contour_only:
            border = _binary_dilate_2d(m, radius=radius) & (~m)
            rgb[border] = col
        else:
            a = alpha if lbl == 1 else alpha * 0.7
            rgb[m] = (1.0 - a) * rgb[m] + a * col
            if show_contour and lbl == 1:
                border = _binary_dilate_2d(m, radius=radius) & (~m)
                rgb[border] = np.array([1.0, 0.92, 0.20], dtype=np.float32)  # crisp yellow LV outline

    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def render_pred_vs_gt_contour_rgb(
    img_2d: np.ndarray,
    pred_seg: np.ndarray,
    gt_seg: np.ndarray,
    contour_width: int = 2,
    highlight_diff: bool = True,
) -> np.ndarray:
    """Overlay AI predicted LV contour (red) and Doctor GT LV contour (green) on one ultrasound image."""
    img = np.asarray(img_2d, dtype=np.float32)
    p_lo, p_hi = np.percentile(img, [1, 99.5]) if img.size > 0 else (0.0, 1.0)
    if p_hi <= p_lo:
        p_lo, p_hi = float(img.min()), float(img.max())
    norm = np.clip((img - p_lo) / (p_hi - p_lo), 0.0, 1.0) if p_hi > p_lo else np.zeros_like(img, dtype=np.float32)
    rgb = np.stack([norm, norm, norm], axis=-1)

    pred_lv = pred_seg == 1
    gt_lv = gt_seg == 1
    radius = max(1, int(contour_width))

    if highlight_diff:
        fp = pred_lv & (~gt_lv)
        fn = gt_lv & (~pred_lv)
        if np.any(fp):
            rgb[fp] = 0.72 * rgb[fp] + 0.28 * np.array([1.0, 0.35, 0.20], dtype=np.float32)
        if np.any(fn):
            rgb[fn] = 0.72 * rgb[fn] + 0.28 * np.array([0.15, 0.90, 0.55], dtype=np.float32)

    gt_border = _binary_dilate_2d(gt_lv, radius=radius) & (~gt_lv)
    pred_border = _binary_dilate_2d(pred_lv, radius=radius) & (~pred_lv)
    overlap = gt_border & pred_border

    rgb[gt_border] = np.array([0.15, 0.95, 0.45], dtype=np.float32)     # GT: bright green
    rgb[pred_border] = np.array([1.0, 0.28, 0.28], dtype=np.float32)    # Pred: bright red
    rgb[overlap] = np.array([1.0, 0.92, 0.25], dtype=np.float32)        # Exact match: yellow

    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
