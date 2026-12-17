"""Reproject local OPENCV_FISHEYE frames to narrower rectilinear views.

Keep the source optical axes and image size. Only the nominal horizontal
fields of view are matched, since the target rig's calibration is unavailable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import grid_sample


# MP4 stem -> (calib.json camera key, target horizontal field of view in degrees).
TARGETS = {
    "camera_rear_left_120fov": ("camera_bl", 70.0),
    "camera_rear_right_120fov": ("camera_br", 70.0),
    "camera_front_tele_60fov": ("camera_fz", 30.0),
}


def _sampling_grid(calib: dict, camera: str, hfov_deg: float) -> torch.Tensor:
    """Map output pixel centers to normalized source coordinates for grid_sample."""
    if calib["distortion_model"][camera] != "OPENCV_FISHEYE":
        raise ValueError(f"{camera}: expected OPENCV_FISHEYE calibration")
    width, height = calib["resolution"][camera]
    fx, fy, cx, cy = calib["intrinsics"][camera]
    k1, k2, k3, k4 = calib["distortion_coeffs"][camera]
    theta_max = calib["theta_max"][camera]
    if not np.isfinite([fx, fy, cx, cy, k1, k2, k3, k4, theta_max]).all() or min(fx, fy) <= 0:
        raise ValueError(f"{camera}: invalid calibration parameters")
    if min(width, height) <= 0 or not 0 < hfov_deg < 180:
        raise ValueError(f"{camera}: invalid resolution or target field of view")

    # Square pixels, centered principal point, and the same camera pose.
    focal = width / (2 * np.tan(np.deg2rad(hfov_deg) / 2))
    x = (np.arange(width) - (width - 1) / 2) / focal
    y = (np.arange(height)[:, None] - (height - 1) / 2) / focal
    radius = np.hypot(x, y)
    theta = np.arctan(radius)
    if theta.max() > theta_max:
        raise ValueError(f"{camera}: target exceeds the calibrated angular range")

    # Project each pinhole ray through the source fisheye lens.
    t2 = theta * theta
    distorted = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = np.divide(distorted, radius, out=np.ones_like(radius), where=radius > 0)
    u = fx * x * scale + cx
    v = fy * y * scale + cy
    if not (0 <= u.min() <= u.max() <= width - 1 and 0 <= v.min() <= v.max() <= height - 1):
        raise ValueError(f"{camera}: target extends outside the source image")

    grid = np.empty((height, width, 2), dtype=np.float32)
    grid[..., 0] = (u + 0.5) * (2 / width) - 1
    grid[..., 1] = (v + 0.5) * (2 / height) - 1
    return torch.from_numpy(grid)


class FisheyeReprojector:
    """Cache one sampling grid per lens for LocalDatasetLoader CPU samples."""

    def __init__(self, path: str | Path):
        calib = json.loads(Path(path).read_text(encoding="utf-8"))
        self.horizontal_fov_deg = {camera: hfov for camera, hfov in TARGETS.values()}
        self.grids = {
            name: _sampling_grid(calib, camera, hfov)
            for name, (camera, hfov) in TARGETS.items()
        }

    def apply_in_place(self, data: dict) -> None:
        """Replace only the three target views in a freshly loaded sample."""
        frames = data["image_frames"]
        names = data["camera_source_names"]
        if frames.ndim != 5 or frames.shape[0] != len(names) or frames.shape[2] != 3:
            raise ValueError("Expected image_frames with shape [camera, time, 3, height, width]")
        if frames.dtype != torch.uint8 or frames.device.type != "cpu":
            raise ValueError("Expected CPU uint8 images from LocalDatasetLoader")
        for name, grid in self.grids.items():
            if names.count(name) != 1 or frames.shape[-2:] != grid.shape[:2]:
                raise ValueError(f"{name}: check camera names and calibrated resolution")
        for name, grid in self.grids.items():
            view = frames[names.index(name)]
            sampled = grid_sample(
                view.float(), grid.expand(len(view), -1, -1, -1),
                mode="bilinear", align_corners=False,
            )
            view.copy_(sampled.round_().clamp_(0, 255))


def main() -> None:
    """Write side-by-side previews for the final camera frame of one sample."""
    from PIL import Image
    from local_dataset_loader import LocalDatasetLoader, load_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib", type=Path, required=True, help="Path to calib.json")
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).resolve().parents[1] / "dataset"
    )
    parser.add_argument("--sample-index", type=int, default=0, help="Zero-based manifest index")
    parser.add_argument("--output", type=Path, default=Path("outputs/fisheye"))
    args = parser.parse_args()
    samples = load_manifest(args.dataset / "inference_samples.json")
    if not 0 <= args.sample_index < len(samples):
        parser.error("--sample-index outside the manifest")
    sample = samples[args.sample_index]
    projector = FisheyeReprojector(args.calib)
    loader = LocalDatasetLoader(args.dataset)
    try:
        data = loader.load(sample["clip_id"], sample["t0_us"])
    finally:
        loader.close()

    last = dict(zip(data["camera_source_names"], data["image_frames"][:, -1], strict=True))
    originals = {name: last[name].clone() for name in TARGETS}
    projector.apply_in_place(data)
    directory = args.output / sample["clip_id"] / f"{sample['t0_us']:012d}"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (camera, hfov) in TARGETS.items():
        pair = torch.cat([originals[name], last[name]], dim=-1).permute(1, 2, 0)
        path = directory / f"{camera}_{hfov:g}deg.png"
        Image.fromarray(pair.numpy()).save(path)
        print(f"Original (left) and reprojected (right): {path}")


if __name__ == "__main__":
    main()
