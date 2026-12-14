"""Use time to improve per-frame pitch calibration.

A broadcast camera moves smoothly, so neighbouring frames carry information
about each other. Three steps, each usable on its own:

1. Image motion. For each pair of consecutive frames, estimate the 3x3
   image-to-image homography M_t (frame t -> frame t+1) by tracking corner
   features (KLT optical flow) and fitting with RANSAC, which ignores moving
   players. If tracking fails (a cut, a replay, a blur), the clip is split
   into segments and nothing is carried across the break.

2. Reject wild frames. Each per-frame calibration ("anchor") is carried along
   the motion to its neighbours and compared. An anchor whose neighbours, by
   median, disagree with it by more than `reject_m` metres on the pitch is
   dropped. Anchors with an implausible camera position are dropped too.

3. Fill and smooth. For every frame, all accepted anchors within `window`
   frames are carried to it along the motion and blended, nearer anchors
   weighted more (weight = exp(-distance / tau)). With tau small this only
   fills gaps; larger tau also smooths jitter.

Homographies here map pitch metres (SoccerNet centred convention, z = 0)
to image pixels: H = P[:, [0, 1, 3]].
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# ---------------------------------------------------------------- helpers

def P_to_H(P):
    return None if P is None else np.asarray(P, float)[:, [0, 1, 3]]


def H_to_P(H):
    """Ground-only projection matrix (z column zero) for the scorer."""
    H = np.asarray(H, float)
    return np.column_stack([H[:, 0], H[:, 1], np.zeros(3), H[:, 2]])


def _norm(H):
    n = np.linalg.norm(H)
    return H / n if n > 0 else H


def camera_position(P):
    """Camera centre C (metres) from a 3x4 projection matrix; z < 0 is above the pitch."""
    P = np.asarray(P, float)
    return -np.linalg.solve(P[:, :3], P[:, 3])


def plausible_camera(P, min_height=3.0, max_height=120.0, max_dist=250.0):
    """Reject cameras underground, absurdly high or far away."""
    try:
        C = camera_position(P)
    except np.linalg.LinAlgError:
        return False
    h = -C[2]
    return bool(np.isfinite(C).all() and min_height <= h <= max_height
                and np.hypot(C[0], C[1]) <= max_dist)


def _apply(H, pts):
    hom = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[:, :2] / hom[:, 2:3], hom[:, 2]


# Pitch grid used to compare and blend homographies (every 5 m x 4 m).
PITCH_GRID = np.array([[x, y] for x in np.arange(-52.5, 52.6, 5.0)
                               for y in np.arange(-34.0, 34.1, 4.0)])


# ------------------------------------------------------------ image motion

def estimate_motion(img_a, img_b, scale=0.5, max_corners=800):
    """Homography mapping image a -> image b (full-resolution pixels).

    Returns (M, n_inliers, inlier_ratio); M is None when tracking fails.
    """
    def prep(img):
        g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    a, b = prep(img_a), prep(img_b)
    p0 = cv2.goodFeaturesToTrack(a, maxCorners=max_corners, qualityLevel=0.01, minDistance=8)
    if p0 is None or len(p0) < 30:
        return None, 0, 0.0
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, winSize=(21, 21), maxLevel=3)
    fb_ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < 1.0)
    p0, p1 = p0[fb_ok], p1[fb_ok]
    if len(p0) < 30:
        return None, int(len(p0)), 0.0
    M, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
    if M is None:
        return None, 0, 0.0
    n_in = int(inl.sum())
    S = np.diag([scale, scale, 1.0])
    M_full = np.linalg.inv(S) @ M @ S
    return _norm(M_full), n_in, n_in / len(p0)


# ------------------------------------------------------------ fusion

@dataclass
class FusionParams:
    reject_m: float = 1.5     # drop an anchor if neighbours disagree by more (metres, median)
    check_k: int = 10         # neighbours on each side used for that check
    window: int = 150         # how far (frames) an anchor may be carried
    tau: float = 5.0          # smoothing scale in frames; ~0 = nearest anchor only
    min_inliers: int = 40     # motion with fewer RANSAC inliers counts as a break
    min_ratio: float = 0.5
    image_size: tuple = (1920, 1080)


def segments_from_motion(motion_ok):
    """Segment id per frame; a failed motion step starts a new segment."""
    seg = np.zeros(len(motion_ok) + 1, int)
    for t, ok in enumerate(motion_ok):
        seg[t + 1] = seg[t] + (0 if ok else 1)
    return seg


def _cumulative(Ms, seg):
    """G[t] maps the image of the first frame of t's segment to frame t."""
    n = len(seg)
    G = np.zeros((n, 3, 3))
    G[0] = np.eye(3)
    for t in range(1, n):
        G[t] = np.eye(3) if seg[t] != seg[t - 1] else _norm(Ms[t - 1] @ G[t - 1])
    Ginv = np.linalg.inv(G)
    return G, Ginv


def _visible(H, size):
    w, h = size
    uv, depth = _apply(H, PITCH_GRID)
    m = (depth > 0) & np.isfinite(uv).all(1)
    m &= (uv[:, 0] > -0.5 * w) & (uv[:, 0] < 1.5 * w) & (uv[:, 1] > -0.5 * h) & (uv[:, 1] < 1.5 * h)
    return m, uv


def disagreement_m(H_ref, H_other, size):
    """Median pitch distance (m) between two homographies over H_ref's visible grid."""
    m, uv = _visible(H_ref, size)
    if m.sum() < 6:
        return np.inf
    try:
        back, _ = _apply(np.linalg.inv(H_other), uv[m])
    except np.linalg.LinAlgError:
        return np.inf
    d = np.linalg.norm(back - PITCH_GRID[m], axis=1)
    return float(np.nanmedian(d)) if np.isfinite(d).any() else np.inf


def fuse(H_raw, Ms, motion_ok, params: FusionParams = FusionParams(), reject=True, fill=True):
    """Combine per-frame calibrations over time.

    H_raw: list of N homographies (pitch -> image) or None for failed frames.
    Ms: N-1 motion homographies (frame t -> t+1) or None; motion_ok: N-1 bools.
    Returns (H_out list, status list) with status in
    {'anchor', 'filled', 'rejected', 'none'}.
    """
    n = len(H_raw)
    size = params.image_size
    Ms = [np.eye(3) if (M is None or not ok) else M for M, ok in zip(Ms, motion_ok)]
    seg = segments_from_motion(motion_ok)
    G, Ginv = _cumulative(Ms, seg)

    def carry(s, t):                       # anchor s's homography carried to frame t
        return _norm(G[t] @ Ginv[s] @ H_raw[s])

    anchors = [t for t in range(n) if H_raw[t] is not None]
    status = ["none"] * n
    accepted = set(anchors)

    if reject:
        for t in anchors:
            nb = [s for s in anchors if s != t and seg[s] == seg[t] and abs(s - t) <= params.check_k]
            if len(nb) >= 2:
                d = [disagreement_m(H_raw[t], carry(s, t), size) for s in nb]
                if np.median(d) > params.reject_m:
                    accepted.discard(t)
                    status[t] = "rejected"

    H_out = [None] * n
    acc = sorted(accepted)
    for t in range(n):
        if not fill:
            if t in accepted:
                H_out[t], status[t] = H_raw[t], "anchor"
            continue
        cand = [s for s in acc if seg[s] == seg[t] and abs(s - t) <= params.window]
        if not cand:
            continue
        tau = max(params.tau, 1e-6)
        dists = np.array([abs(s - t) for s in cand], float)
        w = np.exp(-(dists - dists.min()) / tau)
        if params.tau <= 0.5:              # "fill only": nearest anchor(s) only
            w = (dists == dists.min()).astype(float)
        preds = [carry(s, t) for s in cand]
        H_out[t] = _blend(preds, w, size)
        if H_out[t] is not None:
            status[t] = "anchor" if t in accepted else ("rejected+filled" if status[t] == "rejected" else "filled")
    return H_out, status


def _blend(preds, w, size):
    """Weighted average of homographies, done on projected pitch-grid points."""
    keep = w > 1e-4 * w.max()
    preds = [p for p, k in zip(preds, keep) if k]
    w = w[keep]
    if len(preds) == 1:
        return preds[0]
    uvs, masks = [], []
    for H in preds:
        m, uv = _visible(H, size)
        uvs.append(np.where(m[:, None], uv, 0.0))
        masks.append(m)
    uvs, masks = np.array(uvs), np.array(masks, float)
    wsum = (masks * w[:, None]).sum(0)
    good = wsum >= 0.5 * w.sum()
    if good.sum() < 8:
        return preds[int(np.argmax(w))]
    avg = (uvs * (masks * w[:, None])[..., None]).sum(0)[good] / wsum[good, None]
    H, _ = cv2.findHomography(PITCH_GRID[good], avg, 0)
    return preds[int(np.argmax(w))] if H is None else _norm(H)


# ------------------------------------------------------------ jitter

def jitter_m(H_list, Ms, motion_ok, size=(1920, 1080)):
    """Median per-frame jitter in metres (label-free).

    A fixed pitch point should stay put: carry its image position from frame t
    to t+1 with the image motion, map it back to the pitch with frame t+1's
    calibration, and measure how far it moved.
    """
    out = []
    for t in range(len(H_list) - 1):
        Ha, Hb = H_list[t], H_list[t + 1]
        if Ha is None or Hb is None or not motion_ok[t]:
            continue
        m, uv = _visible(Ha, size)
        inside = m & (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
        if inside.sum() < 6:
            continue
        uv_next, _ = _apply(Ms[t], uv[inside])
        back, _ = _apply(np.linalg.inv(Hb), uv_next)
        out.append(np.nanmedian(np.linalg.norm(back - PITCH_GRID[inside], axis=1)))
    return float(np.median(out)) if out else np.nan
