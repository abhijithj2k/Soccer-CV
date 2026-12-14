"""Score a camera calibration against SoccerNet-GSR pitch-line labels.

How the score works
-------------------
A calibration gives a 3x4 projection matrix P that maps pitch points (metres,
centred on the centre spot, SoccerNet convention) to image pixels. For every
labelled point on a named pitch line we measure:

* pixel error: distance in the image from the labelled point to the same line
  projected with P;
* metre error: distance on the pitch from the labelled point (mapped back
  through the ground-plane homography) to the same line.

Only ground-plane markings are scored (goal posts and crossbars are skipped),
because player positions live on the ground plane.

Left/right ambiguity: a pitch looks the same after a 180-degree turn, so a
calibration can be geometrically right but with "left" and "right" swapped.
Like SoccerNet's own evaluation, we score both orientations and keep the
better one, and record which one was used.

This is a line-reprojection error in the spirit of SoccerNet's camera
evaluation, not the official challenge metric.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 180-degree turn of the pitch about its centre: (x, y, z) -> (-x, -y, z)
_MIRROR = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass
class FrameScore:
    ok: bool                 # a calibration was available for this frame
    px_mean: float = np.nan  # mean pixel error over all labelled points
    px_median: float = np.nan
    m_mean: float = np.nan   # mean metre error on the pitch
    m_median: float = np.nan
    n_points: int = 0
    n_lines: int = 0
    mirrored: bool = False
    px_worst_line: float = np.nan  # mean pixel error of the frame's worst line


def ground_polylines(soccer_pitch) -> dict[str, np.ndarray]:
    """Sampled ground-plane polylines, {line name: (N, 3) array}.

    `soccer_pitch` is an instance of SoccerNet's SoccerPitch class.
    Names are stripped of stray spaces (the class has 'Goal left post left ').
    """
    out = {}
    for name, pts in soccer_pitch.sample_field_points().items():
        arr = np.asarray(pts, dtype=np.float64)
        if np.allclose(arr[:, 2], 0.0):
            out[name.strip()] = arr
    return out


def load_gsr_pitch_labels(label_file: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Read pitch-line labels from a Labels-GameState.json file.

    Returns {frame file name (e.g. '000001.jpg'): {line name: (N, 2) pixels}}.
    Points are stored as fractions of the image size, so they are scaled by
    each image's width and height.
    """
    with open(label_file) as f:
        L = json.load(f)

    images = {str(im["image_id"]): im for im in L.get("images", [])}
    out: dict[str, dict[str, np.ndarray]] = {}
    for ann in L.get("annotations", []):
        if ann.get("supercategory") != "pitch":
            continue
        im = images.get(str(ann["image_id"]))
        if im is None:
            continue
        w = float(im.get("width", 1920))
        h = float(im.get("height", 1080))
        lines = {}
        for name, pts in ann.get("lines", {}).items():
            if not pts:
                continue
            arr = np.array([[p["x"] * w, p["y"] * h] for p in pts], dtype=np.float64)
            lines[name.strip()] = arr
        if lines:
            out[im["file_name"]] = lines
    return out


def _project(P: np.ndarray, pts3d: np.ndarray) -> np.ndarray:
    """Project (N,3) world points; rows behind the camera become NaN."""
    hom = np.c_[pts3d, np.ones(len(pts3d))] @ P.T
    w = hom[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = hom[:, :2] / w[:, None]
    uv[w <= 1e-9] = np.nan
    return uv


def _point_to_polyline(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance from each point (M,2) to a polyline (K,2) made of K-1 segments.

    Segments touching a NaN vertex (behind the camera) are dropped.
    """
    a, b = poly[:-1], poly[1:]
    keep = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return np.full(len(points), np.nan)
    ab = b - a                                     # (S,2)
    ap = points[:, None, :] - a[None, :, :]        # (M,S,2)
    denom = np.maximum((ab * ab).sum(-1), 1e-12)   # (S,)
    t = np.clip((ap * ab[None]).sum(-1) / denom, 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1).min(axis=1)


def _image_to_ground(H_inv: np.ndarray, uv: np.ndarray) -> np.ndarray:
    hom = np.c_[uv, np.ones(len(uv))] @ H_inv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[:, :2] / hom[:, 2:3]


def _score_orientation(P, labels, polylines):
    px_err, m_err, n_lines, per_line = [], [], 0, []
    H = P[:, [0, 1, 3]]                          # ground-plane homography (z = 0)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = None
    for name, uv in labels.items():
        poly3d = polylines.get(name)
        if poly3d is None:                       # goal parts or unknown names
            continue
        n_lines += 1
        e = _point_to_polyline(uv, _project(P, poly3d))
        px_err.append(e)
        if np.isfinite(e).any():
            per_line.append(np.nanmean(e))
        if H_inv is not None:
            ground = _image_to_ground(H_inv, uv)
            m_err.append(_point_to_polyline(ground, poly3d[:, :2]))
    if not px_err:
        return None
    px = np.concatenate(px_err)
    m = np.concatenate(m_err) if m_err else np.full_like(px, np.nan)
    worst = max(per_line) if per_line else np.nan
    return px, m, n_lines, worst


def score_frame(P: np.ndarray | None, labels: dict[str, np.ndarray],
                polylines: dict[str, np.ndarray]) -> FrameScore:
    """Score one frame. P is None when the method gave no calibration."""
    if P is None:
        return FrameScore(ok=False)
    P = np.asarray(P, dtype=np.float64)
    best = None
    for mirrored, Pm in ((False, P), (True, P @ _MIRROR)):
        res = _score_orientation(Pm, labels, polylines)
        if res is None:
            continue
        px, m, n_lines, worst = res
        if not np.isfinite(px).any():
            continue
        mean_px = np.nanmean(px)
        if best is None or mean_px < best[0]:
            best = (mean_px, px, m, n_lines, mirrored, worst)
    if best is None:
        return FrameScore(ok=True)               # calibrated, but nothing scorable
    mean_px, px, m, n_lines, mirrored, worst = best
    return FrameScore(
        ok=True,
        px_mean=float(mean_px),
        px_median=float(np.nanmedian(px)),
        m_mean=float(np.nanmean(m)) if np.isfinite(m).any() else np.nan,
        m_median=float(np.nanmedian(m)) if np.isfinite(m).any() else np.nan,
        n_points=int(np.isfinite(px).sum()),
        n_lines=n_lines,
        mirrored=mirrored,
        px_worst_line=float(worst),
    )


def summarise(scores, thresholds_px=(10.0, 20.0)) -> dict:
    """Summary over many FrameScores.

    completeness: share of frames with a calibration.
    acc@T px: share of ALL frames (failures count as misses) whose mean
              pixel error is at most T, measured at 1920x1080.
    """
    n = len(scores)
    ok = [s for s in scores if s.ok and np.isfinite(s.px_mean)]
    px = np.array([s.px_mean for s in ok])
    m = np.array([s.m_mean for s in ok if np.isfinite(s.m_mean)])
    worst = np.array([s.px_worst_line for s in ok if np.isfinite(s.px_worst_line)])
    out = {
        "frames": n,
        "completeness_pct": 100.0 * sum(s.ok for s in scores) / n if n else np.nan,
        "median_px_error": float(np.median(px)) if len(px) else np.nan,
        "median_m_error": float(np.median(m)) if len(m) else np.nan,
        "median_worst_line_px": float(np.median(worst)) if len(worst) else np.nan,
    }
    for t in thresholds_px:
        out[f"acc@{int(t)}px_pct"] = 100.0 * float((px <= t).sum()) / n if n else np.nan
    return out
