"""Load the six-camera Alpamayo 2 Super trajectory inputs from a ROS bag export."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.spatial.transform import Rotation, Slerp


# Source filenames use the ROS export's lenses with the release's camera IDs.
CAMERAS = (
    (0, "camera_cross_left_120fov"),
    (1, "camera_front_wide_120fov"),
    (2, "camera_cross_right_120fov"),
    (3, "camera_rear_left_120fov"),
    (5, "camera_rear_right_120fov"),
    (6, "camera_front_tele_60fov"),
)
TIME_STEP_US = 100_000
CAMERA_OFFSETS = np.arange(-3, 1, dtype=np.int64) * TIME_STEP_US
HISTORY_OFFSETS = np.arange(-15, 1, dtype=np.int64) * TIME_STEP_US
FUTURE_OFFSETS = np.arange(1, 65, dtype=np.int64) * TIME_STEP_US


def load_manifest(path: Path) -> list[dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    samples = manifest.get("samples") if isinstance(manifest, dict) else manifest
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{path}: expected a nonempty sample list")
    for row, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"{path}: sample {row} must be an object")
        clip_id = sample.get("clip_id")
        t0_us = sample.get("t0_us")
        if (
            not isinstance(clip_id, str)
            or clip_id in {"", ".."}
            or Path(clip_id).name != clip_id
        ):
            raise ValueError(f"{path}: sample {row} must specify a clip directory name")
        if type(t0_us) is not int or t0_us < 0:
            raise ValueError(f"{path}: sample {row} must specify a nonnegative integer t0_us")
    return samples


def read_table(path: Path) -> tuple[pd.DataFrame, dict[bytes, bytes]]:
    table = pq.read_table(path)
    return table.to_pandas(), table.schema.metadata or {}


def verify_timebase(table: pd.DataFrame, origin_ns: int, path: Path) -> np.ndarray:
    times = table["timestamp"].to_numpy(dtype=np.int64)
    stamps_ns = table["timestamp_ns"].to_numpy(dtype=np.int64)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: expected strictly increasing timestamps")
    if not np.array_equal(times, (stamps_ns - origin_ns) // 1_000):
        raise ValueError(f"{path}: timestamps do not match the recorded clip origin")
    return times


class VideoReader:
    """Decode zero-based MP4 frame indices in display order, retaining the last sample."""

    def __init__(self, path: Path):
        self.path = path
        self._container = None
        self._frames = None
        self._next_index = 0
        self._cache = {}

    def close(self) -> None:
        self._frames = None
        self._next_index = 0
        self._cache.clear()
        if self._container is not None:
            self._container.close()
            self._container = None

    def read(self, indices: np.ndarray) -> np.ndarray:
        requested = {int(index) for index in indices}
        if not requested or min(requested) < 0:
            raise ValueError(f"{self.path}: expected nonnegative frame indices")
        frames = {index: self._cache[index] for index in requested & self._cache.keys()}
        missing = requested - frames.keys()
        if missing:
            if self._frames is None or min(missing) < self._next_index:
                self.close()
                self._container = av.open(str(self.path))
                self._frames = self._container.decode(video=0)
            for frame in self._frames:
                index = self._next_index
                self._next_index += 1
                if index in missing:
                    frames[index] = frame.to_ndarray(format="rgb24")
                    missing.remove(index)
                    if not missing:
                        break
        if missing:
            raise ValueError(f"{self.path}: missing video frames {sorted(missing)}")
        self._cache = frames
        return np.stack([frames[int(index)] for index in indices])


class LocalDatasetLoader:
    def __init__(self, root: Path, navigation_csv: Path | None = None,
                 max_camera_error_us: int = 50_000, causal_camera: bool = False,
                 max_nav_age_us: int = 200_000, max_ego_gap_us: int = 100_000):
        self.root = Path(root)
        self.max_camera_error_us = max_camera_error_us
        self.causal_camera = causal_camera
        self.max_nav_age_us = max_nav_age_us
        self.max_ego_gap_us = max_ego_gap_us
        self.clip_id = None
        self.readers = {}
        self.camera_times = {}
        self.navigation = {}
        if navigation_csv is not None:
            source = Path(navigation_csv)
            paths = sorted(source.glob("navigation_text*.csv")) if source.is_dir() else [source]
            if not paths:
                raise FileNotFoundError(f"No navigation_text*.csv files in {source}")
            frames = [
                pd.read_csv(path, dtype={"odom_stamp_ns": "int64", "navigation_text": "string"})
                for path in paths
            ]
            nav = pd.concat(frames, ignore_index=True).dropna(subset=["navigation_text"])
            nav = nav.sort_values("odom_stamp_ns", kind="stable")
            # Older single-file exports may only have timestamps and text.
            groups = nav.groupby("clip_id") if "clip_id" in nav else [(None, nav)]
            for clip_id, rows in groups:
                self.navigation[clip_id] = (
                    rows["odom_stamp_ns"].to_numpy(dtype=np.int64),
                    rows["navigation_text"].tolist(),
                )

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()
        self.camera_times.clear()
        self.clip_id = None

    def _open_clip(self, clip_id: str):
        if clip_id == self.clip_id:
            return
        self.close()
        directory = self.root / "clips" / clip_id
        ego_path = directory / "egomotion.parquet"
        ego, meta = read_table(ego_path)
        self.origin_ns = int(meta[b"clip_origin_timestamp_ns"])
        if meta.get(b"frame_id") != b"map" or meta.get(b"child_frame_id") != b"base_link":
            raise ValueError(f"{ego_path}: expected map -> base_link pose metadata")
        self.ego_times = verify_timebase(ego, self.origin_ns, ego_path)
        self.positions = ego[["x", "y", "z"]].to_numpy(dtype=np.float64)
        quats = ego[["qx", "qy", "qz", "qw"]].to_numpy(dtype=np.float64)
        if len(ego) < 2 or not np.isfinite(self.positions).all() or not np.isfinite(quats).all():
            raise ValueError(f"{ego_path}: invalid egomotion")
        self.slerp = Slerp(self.ego_times.astype(np.float64), Rotation.from_quat(quats))
        for camera_id, name in CAMERAS:
            path = directory / f"{name}.timestamps.parquet"
            ts, camera_meta = read_table(path)
            if b"clip_origin_timestamp_ns" in camera_meta and int(camera_meta[b"clip_origin_timestamp_ns"]) != self.origin_ns:
                raise ValueError(f"{path}: clip origin differs from egomotion")
            times = verify_timebase(ts, self.origin_ns, path)
            indices = ts["frame_index"].to_numpy(dtype=np.int64)
            if np.any(indices < 0) or np.any(np.diff(indices) <= 0):
                raise ValueError(f"{path}: invalid frame_index")
            self.camera_times[camera_id] = (times, indices)
            self.readers[camera_id] = VideoReader(directory / f"{name}.mp4")
        self.clip_id = clip_id

    def _interpolate(self, times: np.ndarray) -> tuple[np.ndarray, Rotation]:
        if times.min() < self.ego_times[0] or times.max() > self.ego_times[-1]:
            raise ValueError("Requested egomotion timestamps outside recorded range")
        right = np.searchsorted(self.ego_times, times, side="left")
        left = np.maximum(right - 1, 0)
        interpolated = self.ego_times[right] != times
        if np.any(interpolated & ((self.ego_times[right] - self.ego_times[left]) > self.max_ego_gap_us)):
            raise ValueError("Egomotion interpolation crosses an excessive recording gap")
        xyz = np.stack([np.interp(times, self.ego_times, self.positions[:, i]) for i in range(3)], axis=-1)
        return xyz, self.slerp(times.astype(np.float64))

    def _camera_indices(self, camera_id: int, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        times, indices = self.camera_times[camera_id]
        if self.causal_camera:
            selected = np.searchsorted(times, targets, side="right") - 1
            if np.any(selected < 0):
                raise ValueError(f"Camera {camera_id}: no causal frame available")
        else:
            right = np.searchsorted(times, targets, side="left").clip(0, len(times) - 1)
            left = (right - 1).clip(0, len(times) - 1)
            selected = np.where(np.abs(times[left] - targets) <= np.abs(times[right] - targets), left, right)
        actual = times[selected]
        if np.any(np.abs(actual - targets) > self.max_camera_error_us):
            raise ValueError(f"Camera {camera_id}: excessive time mismatch; errors (us)={actual-targets}")
        if len(np.unique(selected)) != len(targets):
            raise ValueError(f"Camera {camera_id}: repeated frame in sample")
        return indices[selected], actual

    def _navigation_at(self, t0_ns: int) -> dict | None:
        entries = self.navigation.get(self.clip_id, self.navigation.get(None))
        if entries is None:
            return None
        times, texts = entries
        i = int(np.searchsorted(times, t0_ns, side="right") - 1)
        if i < 0 or t0_ns - int(times[i]) > self.max_nav_age_us * 1000:
            return None
        return {"text": str(texts[i]), "odom_stamp_ns": int(times[i]),
                "age_ns": t0_ns - int(times[i])}

    def load(self, clip_id: str, t0_us: int) -> dict:
        self._open_clip(clip_id)
        history_times = t0_us + HISTORY_OFFSETS
        targets = t0_us + CAMERA_OFFSETS
        history_xyz, history_rot = self._interpolate(history_times)
        t0_xyz = history_xyz[-1].copy()
        t0_rotation = history_rot[-1]
        inv = t0_rotation.inv()
        local_xyz = inv.apply(history_xyz - t0_xyz)
        local_rot = (inv * history_rot).as_matrix()
        images, actual_times, frame_indices = [], [], []
        for camera_id, _ in CAMERAS:
            indices, actual = self._camera_indices(camera_id, targets)
            frames = self.readers[camera_id].read(indices)
            images.append(torch.from_numpy(frames).permute(0, 3, 1, 2))
            actual_times.append(actual)
            frame_indices.append(indices)
        if len({tuple(x.shape) for x in images}) != 1:
            raise ValueError("Camera resolutions differ. Define a common resize policy before stacking.")
        t0_ns = self.origin_ns + t0_us * 1000
        data = {
            "clip_id": clip_id, "t0_us": t0_us, "t0_ns": t0_ns,
            "clip_origin_timestamp_ns": self.origin_ns,
            "image_frames": torch.stack(images),
            "camera_indices": torch.tensor([i for i, _ in CAMERAS], dtype=torch.long),
            "camera_source_names": [name for _, name in CAMERAS],
            "camera_target_us": targets,
            "camera_actual_us": np.stack(actual_times),
            "camera_frame_indices": np.stack(frame_indices),
            "ego_history_xyz": torch.from_numpy(local_xyz).float()[None, None],
            "ego_history_rot": torch.from_numpy(local_rot).float()[None, None],
            "ego_t0_xyz_map": t0_xyz,
            "ego_t0_quat_xyzw_map": t0_rotation.as_quat(),
            "navigation": self._navigation_at(t0_ns),
        }
        navigation = data["navigation"]
        if navigation and (nav_text := navigation["text"].strip()):
            data["nav_text"] = [nav_text]
        future_times = t0_us + FUTURE_OFFSETS
        if future_times[-1] <= self.ego_times[-1]:
            try:
                xyz, rot = self._interpolate(future_times)
            except ValueError:
                pass  # Ground truth is optional for inference.
            else:
                data["ego_future_xyz"] = torch.from_numpy(inv.apply(xyz - t0_xyz)).float()[None, None]
                data["ego_future_rot"] = torch.from_numpy((inv * rot).as_matrix()).float()[None, None]
        return data

