                missing.remove(self.cursor)
        return np.stack([self.cache[int(i)] for i in indices])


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
        self.navigation = None
        if navigation_csv is not None:
            nav = pd.read_csv(navigation_csv, dtype={"odom_stamp_ns": "int64", "navigation_text": "string"})
            nav = nav.dropna(subset=["navigation_text"]).sort_values("odom_stamp_ns", kind="stable")
            self.navigation = (nav["odom_stamp_ns"].to_numpy(dtype=np.int64), nav["navigation_text"].tolist())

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
        if self.navigation is None:
            return None
        times, texts = self.navigation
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
        for camera_id, name in CAMERAS:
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

