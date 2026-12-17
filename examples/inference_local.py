"""Run Alpamayo 2 Super locally using an exported ROS bag dataset."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from local_dataset_loader import FUTURE_OFFSETS, LocalDatasetLoader, load_manifest
from reproject_fisheye import FisheyeReprojector


def main():
    default_dataset = Path(__file__).resolve().parents[1] / "dataset"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=default_dataset)
    p.add_argument("--calib", type=Path,
                   help="Reproject rear sides to 70° and front tele to 30° using calib.json")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--model", type=Path, default=Path.home() / "models/Alpamayo2-Super")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--run-id", default="inf_001",
                        help="Run folder under DATASET/super_labels (default: inf_001)")
    output.add_argument("--output", type=Path, help="Custom output directory containing clip folders")
    navigation = p.add_mutually_exclusive_group()
    navigation.add_argument("--navigation", type=Path,
                            help="Navigation CSV or directory (default: DATASET/navigation)")
    navigation.add_argument("--no-navigation", action="store_true", help="Disable navigation prompts")
    p.add_argument("--nav-cfg-weight", type=float, default=1.5,
                   help="Navigation guidance weight (default: 1.5). Use 1 for prompt-only inference.")
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--limit", type=int, help="Limit number of manifest entries")
    p.add_argument("--diffusion-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-camera-error-us", type=int, default=50_000)
    p.add_argument("--max-nav-age-us", type=int, default=200_000)
    p.add_argument("--max-ego-gap-us", type=int, default=100_000)
    p.add_argument("--causal-camera", action="store_true", help="Use frames at or before each target time")
    p.add_argument("--check-only", action="store_true", help="Check inputs without loading the model")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()
    if not np.isfinite(args.nav_cfg_weight) or args.nav_cfg_weight < 0:
        p.error("--nav-cfg-weight must be finite and nonnegative")
    manifest = load_manifest(args.manifest or args.dataset / "inference_samples.json")
    if not args.run_id or args.run_id == ".." or Path(args.run_id).name != args.run_id:
        p.error("--run-id must be a single directory name")
    output_dir = args.output or args.dataset / "super_labels" / args.run_id
    if args.start_index < 0 or args.start_index >= len(manifest) or (args.limit is not None and args.limit <= 0):
        p.error("Invalid --start-index or --limit")
    end = len(manifest) if args.limit is None else min(len(manifest), args.start_index + args.limit)
    projector = FisheyeReprojector(args.calib) if args.calib else None
    nav_source = args.navigation
    if nav_source is None and not args.no_navigation and (args.dataset / "navigation").is_dir():
        nav_source = args.dataset / "navigation"
    loader = LocalDatasetLoader(args.dataset, nav_source, args.max_camera_error_us,
                                args.causal_camera, args.max_nav_age_us, args.max_ego_gap_us)
    model = None
    if not args.check_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check your PyTorch installation.")
        from alpamayo2_super import helper
        from alpamayo2_super.inference_smoke import validate_model_id
        from alpamayo2_super.models.alpamayo2_super import Alpamayo2Super
        from two_gpu_nav_cfg_demo import prepare_nav_model_inputs, sample_with_nav_cfg
        model_path = str(args.model.expanduser().resolve())
        validate_model_id(model_path)
    try:
        for index in range(args.start_index, end):
            entry = manifest[index]
            clip_id, t0_us = entry["clip_id"], entry["t0_us"]
            out = output_dir / clip_id / f"{t0_us:012d}.json"
            if not args.check_only and args.skip_existing and out.is_file():
                print(f"[{index+1}/{len(manifest)}] Skip {out}", flush=True)
                continue
            data = loader.load(clip_id, t0_us)
            if projector is not None:
                projector.apply_in_place(data)
            has_nav = bool(data.get("nav_text"))
            use_cfg = has_nav and args.nav_cfg_weight != 1.0
            cfg_weight = args.nav_cfg_weight if use_cfg else None
            errors = data["camera_actual_us"] - data["camera_target_us"][None, :]
            print(f"[{index+1}/{len(manifest)}] {clip_id} t0={t0_us} us; "
                  f"images={tuple(data['image_frames'].shape)}; "
                  f"max camera error={np.abs(errors).max()/1000:.3f} ms; "
                  f"GT={'ego_future_xyz' in data}; nav={data['navigation']}; "
                  f"nav CFG={cfg_weight if use_cfg else 'off'}", flush=True)
            if args.check_only:
                if projector is not None:
                    print("Reprojected HFOV (degrees):", projector.horizontal_fov_deg)
                print("camera IDs:", data["camera_indices"].tolist())
                print("camera frame indices:\n", data["camera_frame_indices"])
                print("ego history:", tuple(data["ego_history_xyz"].shape),
                      tuple(data["ego_history_rot"].shape))
                print("last ego pose:", data["ego_history_xyz"][0,0,-1].tolist())
                continue
            if model is None:
                print("Loading local BF16 checkpoint...", flush=True)
                model = Alpamayo2Super.from_pretrained(
                    model_path, dtype=torch.bfloat16, device_map="cuda:0"
                )
                model.eval()
            if use_cfg:
                # Both prompt caches stay on cuda:0 with the VLM and expert.
                inputs = prepare_nav_model_inputs(data, model, data["nav_text"][0])
            else:
                inputs = helper.prepare_model_inputs(data, model.config, model.tokenizer)
            inputs = helper.to_device(inputs, "cuda")
            seed = args.seed + index
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                if use_cfg:
                    xyz, rot, _, extra, cfg_weight = sample_with_nav_cfg(
                        model, inputs, diffusion_steps=args.diffusion_steps,
                        guidance_weight=cfg_weight,
                    )
                else:
                    xyz, rot, _, extra = model.sample_trajectories_from_data(
                        data=inputs, top_p=0.98, temperature=0.6, num_traj_samples=1,
                        diffusion_kwargs={"inference_step": args.diffusion_steps,
                                          "use_classifier_free_guidance": False},
                        return_extra=True,
                    )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            predicted_xyz = xyz[0, 0, 0].float().cpu().numpy()
            predicted_rot = rot[0, 0, 0].float().cpu().numpy()
            if predicted_xyz.shape != (64, 3) or predicted_rot.shape != (64, 3, 3):
                raise ValueError(f"Unexpected trajectory shapes: {predicted_xyz.shape}, {predicted_rot.shape}")
            cot = str(np.asarray(extra["cot"]).reshape(-1)[0])
            result = {
                "clip_id": clip_id, "t0_us": t0_us, "t0_ns": data["t0_ns"],
                "clip_origin_timestamp_ns": data["clip_origin_timestamp_ns"],
                "model": str(args.model), "seed": seed, "diffusion_steps": args.diffusion_steps,
                "trajectory_frame": "base_link_at_t0", "position_unit": "m",
                "ego_t0_xyz_map": data["ego_t0_xyz_map"].tolist(),
                "ego_t0_quat_xyzw_map": data["ego_t0_quat_xyzw_map"].tolist(),
                "camera_ids": data["camera_indices"].tolist(),
                "camera_source_names": data["camera_source_names"],
                "camera_target_us": data["camera_target_us"].tolist(),
                "camera_actual_us": data["camera_actual_us"].tolist(),
                "camera_frame_indices": data["camera_frame_indices"].tolist(),
                "navigation": data["navigation"], "navigation_conditioned": has_nav,
                "use_classifier_free_guidance_nav": use_cfg, "nav_guidance_weight": cfg_weight,
                "cot": cot, "future_offsets_us": FUTURE_OFFSETS.tolist(),
                "pred_xyz": predicted_xyz.tolist(), "pred_rot": predicted_rot.tolist(),
                "inference_seconds": seconds,
            }
            if projector is not None:
                result["fisheye_reprojection"] = {
                    "calibration": str(args.calib),
                    "projection": "pinhole",
                    "horizontal_fov_deg": projector.horizontal_fov_deg,
                }
            if "ego_future_xyz" in data:
                gt = data["ego_future_xyz"][0, 0].numpy()
                error = np.linalg.norm(predicted_xyz[:, :2] - gt[:, :2], axis=-1)
                result.update(gt_xyz=gt.tolist(), ade_m=float(error.mean()), fde_m=float(error[-1]))
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(out)
            print(f"CoC: {cot}\nSaved {out} ({seconds:.2f} s)", flush=True)
            del inputs, xyz, rot, extra, data
    finally:
        loader.close()


if __name__ == "__main__":
    main()

