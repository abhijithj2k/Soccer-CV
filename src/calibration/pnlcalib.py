"""Load PnLCalib once and calibrate frames, with Notebook 3B's settings.

Usage (in Colab, after cloning https://github.com/mguti97/PnLCalib):
    calib = PnLCalibRunner(pnl_dir, weights_dir)
    P = calib(frame_bgr)        # 3x4 projection matrix, or None if it fails
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml


class PnLCalibRunner:
    KP_THRESHOLD = 0.3434      # PnLCalib's published settings (as in Notebook 3B)
    LINE_THRESHOLD = 0.7867

    def __init__(self, pnl_dir, weights_dir, device="cuda:0"):
        import torch
        pnl_dir, weights_dir = Path(pnl_dir), Path(weights_dir)
        for p in (pnl_dir, pnl_dir / "sn_calibration", pnl_dir / "sn_calibration" / "src"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        spec = importlib.util.spec_from_file_location("pnlcalib_inference", pnl_dir / "inference.py")
        self.pnl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.pnl)

        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_calib import FramebyFrameCalib
        self._Calib = FramebyFrameCalib

        with open(pnl_dir / "config/hrnetv2_w48.yaml") as f:
            cfg = yaml.safe_load(f)
        with open(pnl_dir / "config/hrnetv2_w48_l.yaml") as f:
            cfg_l = yaml.safe_load(f)
        self.model_kp, self.model_line = get_cls_net(cfg), get_cls_net_l(cfg_l)
        self.model_kp.load_state_dict(torch.load(weights_dir / "SV_kp", map_location="cpu", weights_only=True))
        self.model_line.load_state_dict(torch.load(weights_dir / "SV_lines", map_location="cpu", weights_only=True))
        self.model_kp.to(device).eval()
        self.model_line.to(device).eval()
        self.pnl.device = device
        self.pnl.transform2 = self.pnl.T.Resize((540, 960))

    def __call__(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        cam = self._Calib(iwidth=w, iheight=h, denormalize=True)
        try:
            params = self.pnl.inference(cam, frame_bgr, self.model_kp, self.model_line,
                                        kp_threshold=self.KP_THRESHOLD,
                                        line_threshold=self.LINE_THRESHOLD, pnl_refine=True)
        except Exception as e:          # a crash on one frame counts as a failed frame
            print("  calibration error:", type(e).__name__, str(e)[:120])
            return None
        return None if params is None else self.pnl.projection_from_cam_params(params)
