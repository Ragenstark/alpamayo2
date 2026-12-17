# Local Alpamayo 2 Super inference and trajectory plots

Run [inference_local.py](inference_local.py) on the Campus Ost recording, then use
[plot_local_trajectory.py](plot_local_trajectory.py) to compare predictions with
recorded trajectories on the Lanelet2 map. The scripts process the samples listed
in `dataset/inference_samples.json`.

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
python examples/inference_local.py --check-only
```

This checks camera frames and egomotion for every manifest entry without
loading the checkpoint. Add `--limit 24` to both commands to process only
the first 24 entries.

The loader reads both CSVs matching `dataset/navigation/navigation_text*.csv`.
For each sample, it selects the latest navigation instruction from the same
clip at or before the sample time, up to 200 ms old. Inference uses the
matched text as a model prompt. Add `--no-navigation` to both commands to
disable navigation, or use `--navigation PATH` to select a CSV or directory.

## 3. Run inference

```bash
python examples/inference_local.py \
  --model "$MODEL" \
  --run-id "$RUN" \
  --nav-cfg-weight 1.5 \
  --diffusion-steps 10 \
  --seed 42
```

Samples with a navigation instruction use classifier-free guidance (CFG) by
default. The expert evaluates prompts with and without navigation at each
diffusion step, keeping both caches on `cuda:0`. The default weight of 1.5
is a starting point for experiments. Use `--nav-cfg-weight 1` to keep the
navigation prompt and skip CFG. Samples without navigation always skip CFG.
Each JSON records `use_classifier_free_guidance_nav` and `nav_guidance_weight`
(null when CFG is off).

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

The plotter automatically loads the Campus Ost map and projection files
from the dataset directory.

```text
dataset/map/
├── lanelet2_map.osm
└── map_projector_info.yaml
```

The plotter reads the WGS84 LocalCartesian projection from the YAML file
beside the OSM map.

```bash
python examples/plot_local_trajectory.py \
  "$RESULTS/clip_000001/000002034623.json" \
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
for result in "$RESULTS"/clip_*/*.json; do
  python examples/plot_local_trajectory.py "$result" \
    --show-navigation --show-coc || break
done
```

The plotter creates the output directories automatically. To overlay all
predictions from one clip in a single image, pass the files together.

```bash
python examples/plot_local_trajectory.py "$RESULTS"/clip_000001/*.json
```

The plotter derives the run ID from the JSON path. For a single clip, the
combined image goes to `dataset/visualizations/$RUN/clip_000001_overview.png`.
Use `--output` to specify a different image path.
