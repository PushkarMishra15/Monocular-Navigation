"""Runs MapAnything on all pictures of a scan together. Started by depth.py in MapAnything's own
Python environment, because its packages clash with the server's. Must not import the server.

usage: python mapanything_runner.py <job.json> <model folder>
job: {"out": folder, "groups": [[{"id", "image", "K", "R", "C"}, ...], ...]}  upright pictures, OpenCV poses.
Pictures of one group are seen together. Writes <out>/<id>.npz: depth (metres, along the axis; 0 = unsure) and K,
both for the small picture the model works on.
"""
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import cv2
import numpy as np
import torch
from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs


def load(group):
    views = []
    for v in group:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3], pose[:3, 3] = v["R"], v["C"]
        img = cv2.cvtColor(cv2.imread(v["image"]), cv2.COLOR_BGR2RGB)
        views.append(dict(img=torch.from_numpy(img), intrinsics=torch.tensor(v["K"], dtype=torch.float32),
                          camera_poses=torch.from_numpy(pose), is_metric_scale=torch.tensor([True])))
    return preprocess_inputs(views)


def main(job_file, model_dir):
    job = json.load(open(job_file))
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = MapAnything.from_pretrained(model_dir).to(device).eval()
    for group in job["groups"]:
        t, views = time.time(), load(group)
        small = [v["intrinsics"][0].cpu().numpy() for v in views]
        with torch.no_grad():
            out = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=True,
                              amp_dtype="bf16", apply_mask=True, mask_edges=True)
        for v, K, p in zip(group, small, out):
            depth = p["depth_z"][0, ..., 0].float().cpu().numpy()
            np.savez(os.path.join(job["out"], f"{v['id']:05d}.npz"), depth=np.nan_to_num(depth), K=K)
        del out
        used = 0
        if device == "mps":
            used = torch.mps.driver_allocated_memory() / 1e9
            torch.mps.empty_cache()
        print(f"{len(group)} pictures in {time.time() - t:.0f} s, GPU memory {used:.1f} GB", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
