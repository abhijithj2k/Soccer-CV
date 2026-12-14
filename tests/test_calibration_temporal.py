"""Checks the temporal calibration module on a synthetic panning broadcast camera.

Run:  python tests/test_calibration_temporal.py
"""
import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.calibration.temporal import (FusionParams, P_to_H, disagreement_m, estimate_motion,
                                      fuse, jitter_m, plausible_camera)

SIZE = (1920, 1080)
rng = np.random.default_rng(0)


def camera(pan=0.0, tilt=0.0, f=1600.0, C=(0.0, 55.0, -18.0)):
    """Broadcast camera at C looking at the pitch centre, then panned/tilted (degrees)."""
    C = np.asarray(C, float)
    z = -C / np.linalg.norm(C)
    x = np.cross(z, [0, 0, -1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    a, b = np.radians(pan), np.radians(tilt)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = Rx @ Ry @ R
    K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    return K @ R @ np.c_[np.eye(3), -C]


# ---- 1. motion estimation on a synthetic textured image
img = (rng.random((1080, 1920)) * 255).astype(np.uint8)
img = cv2.GaussianBlur(img, (0, 0), 3)
M_true = np.array([[1.01, 0.002, 12.0], [0.001, 1.005, -6.0], [1e-6, 0, 1.0]])
img2 = cv2.warpPerspective(img, M_true, SIZE)
M_est, n_in, ratio = estimate_motion(img, img2)
pts = np.array([[400, 300], [1500, 300], [960, 800], [200, 900]], float)
err = np.abs(cv2.perspectiveTransform(pts[None], M_est)[0] - cv2.perspectiveTransform(pts[None], M_true)[0]).max()
print(f"motion: {n_in} inliers, ratio {ratio:.2f}, max point error {err:.2f} px")
assert err < 1.0

# ---- 2. plausibility
assert plausible_camera(camera())
assert not plausible_camera(camera(C=(0, 55, 18)))      # camera below the pitch

# ---- 3. synthetic 300-frame clip
N = 300
t = np.arange(N)
pans = 12 * np.sin(t / 60)
tilts = 2 * np.sin(t / 45)
focals = 1600 + 300 * np.sin(t / 80)
H_true = [P_to_H(camera(p, q, f)) for p, q, f in zip(pans, tilts, focals)]

# image motion = true frame-to-frame homography with a little noise
Ms, ok = [], []
for k in range(N - 1):
    M = H_true[k + 1] @ np.linalg.inv(H_true[k])
    J = np.eye(3) + np.diag([1, 1, 0]) * rng.normal(0, 2e-4, 3) + np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]]) * rng.normal(0, 0.2, (3, 3))
    Ms.append(J @ M)
    ok.append(True)

# raw per-frame calibrations: noisy, with a 60-frame failure run, random failures, 6 wild frames
H_raw = []
for k in range(N):
    if 100 <= k < 160 or rng.random() < 0.05:
        H_raw.append(None)
        continue
    P = camera(pans[k] + rng.normal(0, 0.12), tilts[k] + rng.normal(0, 0.08), focals[k] * (1 + rng.normal(0, 0.004)))
    H_raw.append(P_to_H(P))
wild = [30, 31, 200, 201, 202, 250]
for k in wild:
    H_raw[k] = P_to_H(camera(pans[k] + 9, tilts[k] - 3, focals[k]))


def evaluate(H_list):
    errs = [disagreement_m(H_true[k], H, SIZE) for k, H in enumerate(H_list) if H is not None]
    cover = 100 * sum(H is not None for H in H_list) / N
    good = 100 * sum(e <= 0.5 for e in errs) / N
    return cover, float(np.median(errs)), good, jitter_m(H_list, Ms, ok, SIZE)


rows = {
    "raw": H_raw,
    "+reject": fuse(H_raw, Ms, ok, FusionParams(), reject=True, fill=False)[0],
    "+fill (tau 0)": fuse(H_raw, Ms, ok, FusionParams(tau=0), reject=True, fill=True)[0],
    "+smooth (tau 5)": fuse(H_raw, Ms, ok, FusionParams(tau=5), reject=True, fill=True)[0],
}
print(f"{'variant':16} cover%  median_m  within0.5m%  jitter_m")
res = {}
for name, H_list in rows.items():
    res[name] = evaluate(H_list)
    c, m, g, j = res[name]
    print(f"{name:16} {c:6.1f}  {m:8.3f}  {g:10.1f}  {j:8.3f}")

_, status = fuse(H_raw, Ms, ok, FusionParams(), reject=True, fill=False)
caught = [k for k in wild if status[k] == "rejected"]
false_rej = [k for k, s in enumerate(status) if s == "rejected" and k not in wild]
print("wild frames rejected:", caught, "| good frames wrongly rejected:", len(false_rej))

assert len(caught) == len(wild), "every wild frame should be rejected"
assert len(false_rej) <= 3
assert res["+fill (tau 0)"][0] > 99, "the failure run should be filled"
assert res["+smooth (tau 5)"][1] < res["raw"][1], "smoothing should lower the median error"
assert res["+smooth (tau 5)"][3] < res["raw"][3], "smoothing should lower jitter"
assert res["+smooth (tau 5)"][2] > res["raw"][2], "more frames within 0.5 m than raw"
print("temporal tests passed")
