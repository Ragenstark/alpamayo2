# Local Alpamayo 2 Super inference and trajectory plots

Run [inference_local.py](inference_local.py) on the Campus Ost recording, then use
[plot_local_trajectory.py](plot_local_trajectory.py) to compare predictions with
recorded trajectories on the Lanelet2 map. The current manifest contains six
samples per clip for clips 1–4, giving 24 JSON files and 24 individual PNGs.

## 1. Activate the virtual environment

Run the commands in order in one Bash session. If the project environment
has not been created yet, follow the [setup instructions](../README.md#setup).

```bash
cd ~/alpamayo2
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

DATA="$PWD/dataset"
MODEL="$HOME/models/Alpamayo2-Super"
RUN=inf_001
RESULTS="$DATA/super_labels/$RUN"
```

Set `MODEL` to the directory containing the local checkpoint. Inference uses
BF16 on `cuda:0`. The scripts create the result and image directories as needed.

Each run has matching result and visualization folders. The first sample
uses these paths.

```text
dataset/
├── super_labels/
│   └── inf_001/
│       └── clip_000001/
│           └── 000002034623.json
└── visualizations/
    └── inf_001/
        ├── clip_000001/
        │   └── 000002034623.png
        └── clip_000001_overview.png
```

For a new experiment, change `RUN` to `inf_002` and rerun the setup block.
If the JSON files already exist, go directly to step 4 after setup.

## 2. Check the exported data

```bash
inputs=(
  --dataset "$DATA"
  --manifest "$DATA/inference_samples.json"
  --navigation "$DATA/navigation/navigation_text1.csv"
  --limit 24
)
python examples/inference_local.py "${inputs[@]}" --check-only
```

This checks camera frames and egomotion without loading the checkpoint.
`--limit` counts manifest entries. The first 24 entries in this manifest cover
clips 1–4. The loader matches each timestamp to the latest navigation entry
at or before it, up to 200 ms old.

**Navigation is recorded metadata only.** The local script saves the matched
text for display and sets `navigation_conditioned` to `false`.

## 3. Run inference

```bash
python examples/inference_local.py "${inputs[@]}" \
  --model "$MODEL" \
  --run-id "$RUN" \
  --diffusion-steps 10 \
  --seed 42
```

The default run is `inf_001`. Reusing a run ID overwrites matching results.
Append `--skip-existing` to resume a run with the same settings. For a custom
directory, replace `--run-id "$RUN"` with `--output "$RESULTS"`.
Each sample produces `$RESULTS/<clip_id>/<t0_us padded to 12 digits>.json`.
The first sample at 2.034623 seconds produces
`clip_000001/000002034623.json`.

Each record contains a 64-point prediction at 0.1-second intervals, the
vehicle pose at the prediction time, and the model's Chain of Causation (CoC)
text. When the full 6.4 seconds of future egomotion are available, the record
also includes ground truth and the mean and final XY displacement errors
(`ade_m` and `fde_m`).

## 4. Plot one prediction

Place the two Campus Ost map files under `~/alpamayo2/dataset/map/` as shown
below, or set `MAP` to the directory where you keep them. Only plotting
requires these files.

```text
dataset/map/
├── lanelet2_map.osm
└── map_projector_info.yaml
```

The plotter reads the WGS84 LocalCartesian projection from the YAML file
beside the OSM map.

```bash
MAP="$DATA/map"
python examples/plot_local_trajectory.py \
  "$RESULTS/clip_000001/000002034623.json" \
  --osm "$MAP/lanelet2_map.osm" \
  --show-navigation --show-coc
```

The solid line shows the prediction. The dashed orange line shows ground
truth when available. The dark dot and arrow mark the vehicle position and
heading at the prediction time. Omit the two `--show-*` flags for a map-only
figure. Use `--margin 20` to increase the default 10 m padding to 20 m.

The plotter rotates each local point by `ego_t0_quat_xyzw_map` and adds
`ego_t0_xyz_map` before plotting east and north in meters. This reverses
the conversion to `base_link_at_t0` in [local_dataset_loader.py](local_dataset_loader.py).

## 5. Save one image per result

```bash
for result in "$RESULTS"/clip_00000{1..4}/*.json; do
  python examples/plot_local_trajectory.py "$result" \
    --osm "$MAP/lanelet2_map.osm" \
    --show-navigation --show-coc || break
done
```

The plotter creates the output directories automatically. To overlay all
six predictions from one clip in a single image, pass the files together.

```bash
python examples/plot_local_trajectory.py "$RESULTS"/clip_000001/*.json \
  --osm "$MAP/lanelet2_map.osm"
```

The plotter derives the run ID from the JSON path. For a single clip, the
combined image goes to `dataset/visualizations/$RUN/clip_000001_overview.png`.
Use `--output` to specify a different image path.
