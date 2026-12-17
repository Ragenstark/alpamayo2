"""Plot local Alpamayo inference results over a Lanelet2 OSM map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import fill
from xml.etree import ElementTree as ET

import numpy as np
import yaml
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation


def wgs84_to_ecef(latitude: np.ndarray, longitude: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Convert radians and ellipsoid height to geocentric Cartesian coordinates."""
    eccentricity_squared = 6.6943799901413165e-3
    radius = 6_378_137.0 / np.sqrt(1 - eccentricity_squared * np.sin(latitude) ** 2)
    return np.stack(
        [
            (radius + height) * np.cos(latitude) * np.cos(longitude),
            (radius + height) * np.cos(latitude) * np.sin(longitude),
            (radius * (1 - eccentricity_squared) + height) * np.sin(latitude),
        ],
        axis=-1,
    )


def read_osm(osm_path: Path, projector_path: Path) -> tuple[list[np.ndarray], list[np.ndarray]]:
    config = yaml.safe_load(projector_path.read_text(encoding="utf-8"))
    if (
        not isinstance(config, dict)
        or config.get("projector_type") != "LocalCartesian"
        or config.get("vertical_datum") != "WGS84"
    ):
        raise ValueError(f"{projector_path}: expected a LocalCartesian projector with WGS84 datum")
    origin = config["map_origin"]
    lat0, lon0 = np.radians([origin["latitude"], origin["longitude"]])
    reference = wgs84_to_ecef(lat0, lon0, origin["altitude"])
    east_north = np.array(
        [
            [-np.sin(lon0), np.cos(lon0), 0],
            [-np.sin(lat0) * np.cos(lon0), -np.sin(lat0) * np.sin(lon0), np.cos(lat0)],
        ]
    )

    root = ET.parse(osm_path).getroot()
    nodes = root.findall("node")
    if not nodes:
        raise ValueError(f"{osm_path}: OSM contains no nodes")
    geographic = []
    for node in nodes:
        elevation = node.find("tag[@k='ele']")
        height = float(elevation.attrib["v"]) if elevation is not None else 0.0
        geographic.append((float(node.attrib["lat"]), float(node.attrib["lon"]), height))
    coordinates = np.asarray(geographic)
    lat_lon = np.radians(coordinates[:, :2])
    heights = coordinates[:, 2]
    projected = (wgs84_to_ecef(*lat_lon.T, heights) - reference) @ east_north.T
    points = {node.attrib["id"]: xy for node, xy in zip(nodes, projected)}
    ways = {
        way.attrib["id"]: np.array([points[node.attrib["ref"]] for node in way.findall("nd")])
        for way in root.findall("way")
    }

    polygons = []
    boundary_ids = set()
    for relation in root.findall("relation"):
        if relation.find("tag[@k='type'][@v='lanelet']") is None:
            continue
        members = {
            member.attrib["role"]: member.attrib["ref"]
            for member in relation.findall("member[@type='way']")
        }
        if "left" not in members or "right" not in members:
            continue
        bound_ids = members["left"], members["right"]
        left, right = (ways[way_id] for way_id in bound_ids)
        if len(left) < 2 or len(right) < 2:
            continue
        same = np.linalg.norm(left[0] - right[0]) + np.linalg.norm(left[-1] - right[-1])
        opposite = np.linalg.norm(left[0] - right[-1]) + np.linalg.norm(left[-1] - right[0])
        if same > opposite:
            right = right[::-1]
        polygons.append(np.concatenate([left, right[::-1]]))
        boundary_ids.update(bound_ids)

    boundary_ids.update(
        way.attrib["id"] for way in root.findall("way") if way.find("tag[@k='highway']") is not None
    )
    lines = [ways[way_id] for way_id in sorted(boundary_ids) if len(ways[way_id]) >= 2]
    if not lines:
        raise ValueError(f"{osm_path}: no Lanelet2 boundaries or OSM highway ways found")
    return polygons, lines


def read_results(paths: list[Path]) -> list[dict]:
    results = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        samples = payload if isinstance(payload, list) else [payload]
        if not samples or not all(isinstance(sample, dict) for sample in samples):
            raise ValueError(f"{path}: expected an inference record or a list of records")
        results.extend(samples)
    return results


def to_map(result: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    if result.get("trajectory_frame", "base_link_at_t0") != "base_link_at_t0":
        raise ValueError("Expected trajectories in base_link_at_t0 coordinates")
    if result.get("position_unit", "m") != "m":
        raise ValueError("Expected trajectory positions in meters")
    origin = np.asarray(result["ego_t0_xyz_map"], dtype=float)
    quaternion = np.asarray(result["ego_t0_quat_xyzw_map"], dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("ego_t0_xyz_map must contain three finite coordinates")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("ego_t0_quat_xyzw_map must contain four finite quaternion components")
    rotation = Rotation.from_quat(quaternion)
    predicted = np.asarray(result["pred_xyz"], dtype=float)
    if predicted.ndim == 2:
        predicted = predicted[None, ...]
    if (
        predicted.ndim != 3
        or predicted.shape[-1] != 3
        or not predicted.size
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("pred_xyz must contain finite coordinates with shape (T, 3) or (N, T, 3)")
    predictions_map = rotation.apply(predicted.reshape(-1, 3)) + origin
    predictions_xy = predictions_map.reshape(predicted.shape)[..., :2]

    truth_xy = None
    if result.get("gt_xyz") is not None:
        truth = np.asarray(result["gt_xyz"], dtype=float)
        if (
            truth.ndim != 2
            or truth.shape[-1] != 3
            or not truth.size
            or not np.isfinite(truth).all()
        ):
            raise ValueError("gt_xyz must contain finite coordinates with shape (T, 3)")
        truth_xy = (rotation.apply(truth) + origin)[:, :2]
    return origin[:2], rotation.apply([1., 0., 0.])[:2], predictions_xy, truth_xy


def plot_results(
    results: list[dict], osm_path: Path, projector_path: Path, margin: float,
    *, show_coc: bool = False, show_navigation: bool = False,
) -> Figure:
    polygons, lines = read_osm(osm_path, projector_path)
    text_panels = []
    for enabled, field, title in (
        (show_navigation, "navigation", "Recorded navigation"),
        (show_coc, "cot", "CoC · Chain of Causation"),
    ):
        if not enabled:
            continue
        sections = []
        for result in results:
            value = result.get(field)
            if field == "navigation":
                value = (value or {}).get("text")
            text = str(value or "Unavailable")
            if len(results) > 1:
                text = f"{result['clip_id']} · t0 {result['t0_us'] / 1e6:.6f} s — {text}"
            sections.append("\n".join(fill(line, width=97) for line in text.splitlines()))
        body = "\n\n".join(sections)
        text_panels.append((title, body, 0.55 + 0.24 * (body.count("\n") + 1)))

    heights = [height for _, _, height in text_panels]
    figure = Figure(figsize=(9, 8 + sum(heights)), layout="constrained")
    axis, *panels = figure.subplots(
        1 + len(heights), 1, squeeze=False, gridspec_kw={"height_ratios": [7.4, *heights]},
    )[:, 0]
    for panel, (title, body, _) in zip(panels, text_panels):
        panel.set(xticks=[], yticks=[], facecolor="#f7fafc")
        for spine in panel.spines.values():
            spine.set_color("#cad8e0")
        panel.annotate(
            title, xy=(0.02, 1), xycoords="axes fraction",
            xytext=(0, -8), textcoords="offset points", va="top", fontsize=10,
            fontweight="bold", color="#1d3042",
        )
        panel.annotate(
            body, xy=(0.02, 1), xycoords="axes fraction",
            xytext=(0, -26), textcoords="offset points", va="top", fontsize=10,
            color="#23384a", parse_math=False,
        )
    axis.set_facecolor("#f7fafc")
    axis.add_collection(PolyCollection(polygons, facecolor="#dfe9ef", edgecolor="none", zorder=1))
    axis.add_collection(LineCollection(lines, colors="#9aadb8", linewidths=0.85, zorder=2))

    colors = ["#067d83", "#875ab7", "#376acf", "#a84b73", "#61823b", "#795549"]
    visible_points = []
    prediction_index = 0
    truth_plotted = False
    for index, result in enumerate(results):
        origin, heading, predictions, truth = to_map(result)
        suffix = ""
        if len(results) > 1:
            suffix = f" · {result['clip_id']} · t0 {result['t0_us'] / 1e6:.6f} s"
        visible_points.append(origin[None, :])
        for mode, prediction in enumerate(predictions):
            color = colors[prediction_index % len(colors)]
            prediction_index += 1
            label = "Prediction" if len(predictions) == 1 else f"Prediction {mode + 1}"
            path = np.vstack([origin, prediction])
            axis.plot(*path.T, color=color, linewidth=2.3, label=label + suffix, zorder=5)
            axis.scatter(*prediction[-1], color=color, s=28, zorder=6)
            visible_points.append(prediction)
        if truth is not None:
            path = np.vstack([origin, truth])
            axis.plot(
                *path.T, color="#c67828", linestyle="--", linewidth=2.3,
                label="Ground truth" if not truth_plotted else None, zorder=4,
            )
            axis.scatter(*truth[-1], color="#c67828", s=28, zorder=4)
            visible_points.append(truth)
            truth_plotted = True
        axis.scatter(
            *origin, s=39, color="#1d3042", label="Ego at t0" if index == 0 else None, zorder=7,
        )
        axis.annotate(
            "", xy=origin + heading * 1.8, xytext=origin,
            arrowprops={"arrowstyle": "->", "color": "#1d3042"}, zorder=7,
        )

    points = np.concatenate(visible_points)
    lower, upper = points.min(axis=0) - margin, points.max(axis=0) + margin
    axis.set(
        xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]),
        xlabel="Map x · east (m)", ylabel="Map y · north (m)",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color="#cad8e0", alpha=0.55, linewidth=0.65, zorder=0)
    axis.legend(loc="upper right", framealpha=0.95, fontsize=8.5)
    if len(results) == 1:
        sample = results[0]
        sample_label = f"{sample['clip_id']} · t0 {sample['t0_us'] / 1e6:.6f} s"
        axis.set_title(sample_label, loc="left", fontsize=12)
    else:
        axis.set_title(f"{len(results)} inference samples", loc="left", fontsize=12)
    figure.suptitle("Alpamayo 2 Super · Top-down trajectory", fontsize=17, fontweight="bold")
    figure.supxlabel(f"OSM · {osm_path.name}", fontsize=9, color="#4c6475")
    return figure


def default_plot_path(results: list[Path]) -> Path:
    first = results[0]
    clip = first.parent
    run = clip.parent
    if run.parent.name == "super_labels" and clip.name.startswith("clip_"):
        plots = run.parent.parent / "visualizations" / run.name
        if len(results) == 1:
            return plots / clip.name / first.with_suffix(".png").name
        if all(path.parent == clip for path in results):
            return plots / f"{clip.name}_overview.png"
    return first.with_suffix(".png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="Inference JSON file(s)")
    parser.add_argument(
        "--osm", type=Path, help="Lanelet2 map (default: DATASET/map/lanelet2_map.osm)"
    )
    parser.add_argument(
        "--projector-info", type=Path,
        help="Projection YAML (default: map_projector_info.yaml beside the OSM)",
    )
    parser.add_argument(
        "--output", type=Path, help="Plot path (default: mirror super_labels/RUN under visualizations/RUN)"
    )
    parser.add_argument(
        "--margin", type=float, default=10.0, help="Padding around the trajectories, in meters"
    )
    parser.add_argument("--show-coc", action="store_true", help="Include the recorded CoC text")
    parser.add_argument("--show-navigation", action="store_true", help="Include the navigation text")
    args = parser.parse_args()
    if not np.isfinite(args.margin) or args.margin <= 0:
        parser.error("--margin must be positive and finite")
    destination = args.output or default_plot_path(args.results)
    labels = args.results[0].resolve().parent.parent.parent
    dataset = labels.parent if labels.name == "super_labels" else Path(__file__).resolve().parents[1] / "dataset"
    osm = args.osm or dataset / "map" / "lanelet2_map.osm"
    projector = args.projector_info or osm.with_name("map_projector_info.yaml")
    if destination.resolve() in {path.resolve() for path in [*args.results, osm, projector]}:
        parser.error("--output must be a separate plot file")
    try:
        figure = plot_results(
            read_results(args.results), osm, projector, args.margin,
            show_coc=args.show_coc, show_navigation=args.show_navigation,
        )
    except (OSError, KeyError, TypeError, ValueError, ET.ParseError, yaml.YAMLError) as error:
        parser.error(str(error))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=170)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
