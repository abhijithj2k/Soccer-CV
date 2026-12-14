"""Checks the calibration scorer on synthetic cameras with known answers.

Run:  PNLCALIB_DIR=/path/to/PnLCalib python tests/test_calibration_scoring.py
"""
import sys, json, tempfile, numpy as np
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Path to a PnLCalib clone, for SoccerNet's SoccerPitch class
sys.path.insert(0, os.path.join(os.environ.get("PNLCALIB_DIR", "PnLCalib"), "sn_calibration", "src"))
from soccerpitch import SoccerPitch
from src.calibration.scoring import ground_polylines, score_frame, summarise, load_gsr_pitch_labels, _project, _MIRROR

def camera(C, target, f=1600., pan_deg=0.):
    C=np.asarray(C,float); z=np.asarray(target,float)-C; z/=np.linalg.norm(z)
    up=np.array([0,0,-1.]); x=np.cross(z,up); x/=np.linalg.norm(x); y=np.cross(z,x)
    R=np.stack([x,y,z])
    if pan_deg:
        a=np.radians(pan_deg); Rz=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); R=Rz@R
    K=np.array([[f,0,960],[0,f,540],[0,0,1]]); It=np.eye(4)[:-1]; It[:,-1]=-C
    return K@R@It

polys=ground_polylines(SoccerPitch())
print("ground lines:", len(polys), sorted(polys)[:4])
P=camera([0,55,-18],[-20,0,0])
rng=np.random.default_rng(0)
def make_labels(P, noise):
    lab={}
    for n,p in polys.items():
        uv=_project(P,p); m=np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<1920)&(uv[:,1]>=0)&(uv[:,1]<1080)
        if m.sum()>=10:
            idx=np.linspace(0,m.sum()-1,12).astype(int); pts=uv[m][idx]
            # displace perpendicular-ish: random isotropic noise
            lab[n]=pts+rng.normal(0,noise,pts.shape)
    return lab
lab=make_labels(P,0.0)
print("visible lines in synthetic frame:", list(lab))
s=score_frame(P,lab,polys); print("exact:", s)
assert s.px_mean<1e-6 and not s.mirrored
lab2=make_labels(P,2.0); s=score_frame(P,lab2,polys); print("2px noise:", round(s.px_mean,2), round(s.m_mean,3))
assert 0.5<s.px_mean<2.5
s=score_frame(P@_MIRROR,lab,polys); print("mirrored camera:", round(s.px_mean,6), s.mirrored)
assert s.mirrored and s.px_mean<1e-6
for d in (0.25,0.5,1,2):
    s=score_frame(camera([0,55,-18],[-20,0,0],pan_deg=d),lab,polys); print(f"pan error {d} deg -> {s.px_mean:.1f}px, {s.m_mean:.2f}m")
print("failure:", score_frame(None,lab,polys))
print(summarise([score_frame(P,lab2,polys), score_frame(None,lab,polys)]))
# label loader
L={"images":[{"image_id":"1","file_name":"000001.jpg","width":1920,"height":1080}],
   "annotations":[{"image_id":"1","supercategory":"pitch","lines":{n:[{"x":u/1920,"y":v/1080} for u,v in pts] for n,pts in lab.items()}},
                  {"image_id":"1","supercategory":"object","bbox_image":{}}]}
f=tempfile.NamedTemporaryFile("w",suffix=".json",delete=False); json.dump(L,f); f.close()
got=load_gsr_pitch_labels(f.name)["000001.jpg"]
assert set(got)==set(lab) and all(np.allclose(got[k],lab[k]) for k in lab); print("label loader OK")
