# Road vehicle detection and speed estimation (Ultralytics YOLO)

Python CLI built on **Ultralytics YOLO** for vehicle detection and multi-object tracking on road surveillance video or camera streams. Speed can come from either **two virtual gate lines** or **homography** on the road plane, with overlays and export to **MP4** and **CSV**.

## Requirements

- Python 3.10+ (see `pyproject.toml` for the project’s current constraint)
- Dependencies are listed in `pyproject.toml` (`ultralytics`, `opencv-python-headless`, `numpy`, `pandas`, `PyYAML`, etc.)

## Install

```bash
cd /path/to/speed_detector
uv sync
# dev deps (pytest)
uv sync --group dev
```

Or install the project with pip from the directory that contains `pyproject.toml`.

## Configuration

Copy the example and edit for your scene:

```bash
cp config.example.yaml config.yaml
```

- **`model_path`**: YOLO weights path. The example uses `yolo26n.pt`; if your `ultralytics` build does not support that name, point to any local weights (e.g. `yolov8n.pt`) via config or `--model` without changing code.
- **`calibration.image_points`**: At least four pixel points on the image, ideally corners of a rectangle on the road surface.
- **`calibration.world_points_meters`**: Matching plane coordinates in meters (measured or from drawings), one-to-one with `image_points`.
- **`speed_method`**: `auto` (default), `virtual_gate`, `homography`, or `none`. With `auto`, valid `virtual_gates` take precedence; otherwise homography is used if `calibration` is valid.
- **`virtual_gates`**: `line_1` and `line_2` are each `[[x,y],[x,y]]` defining a line in the image; **`distance_m`** is the **measured on-road distance in meters** along the travel direction between those two lines; **`direction`** is `1_to_2` (cross `line_1` then `line_2`), `2_to_1`, or `either` (bidirectional). Gate speed is segment-averaged speed; it is less sensitive to oblique perspective but needs **accurate `distance_m`** and **correct line placement**.
- **`speed`**: For homography mode: `window_size`, `min_window_duration_s`, etc. For gate mode, `min_speed_kmh` / `max_speed_kmh` / `ema_alpha` are still read from here if not set under `virtual_gates`.

With no valid gates and no homography, the program still **detects and tracks**, but does **not** invent speeds; `speed_kmh` (and related fields) stay empty in CSV. Gate-only without `calibration` leaves `world_x_m` / `world_y_m` empty; you may keep `calibration` to still export world coordinates in gate mode (optional).

## Run

```bash
python -m speed_detector.cli \
  --source test.mp4 \
  --config config.example.yaml \
  --output-video out.mp4 \
  --output-csv speeds.csv \
  --save-video
```

Common flags:

| Flag | Meaning |
|------|---------|
| `--source` | Local file, camera index (e.g. `0`), or RTSP/HTTP URL |
| `--model` | Override weights path from config |
| `--config` | YAML config path |
| `--output-video` / `--save-video` | Write annotated video |
| `--output-csv` | CSV path (can also be set in config) |
| `--conf` / `--iou` / `--imgsz` / `--device` / `--tracker` | Detection / tracking |
| `--fps` | Override timeline when container FPS is wrong |
| `--show` | Live preview; press **q** to quit |

You can also run `python main.py ...` or the `speed-detector` console script if installed.

## Homography calibration on your own video

1. Pick at least **four** corresponding points on the **same** road plane in a frame or snapshot; keep order consistent (e.g. clockwise: near-left, near-right, far-right, far-left).
2. Measure the quadrilateral in the real world or define a local frame to obtain **`world_points_meters`** (meters).
3. Write pixel coordinates to **`image_points`**, matching `world_points_meters`, under `calibration` in YAML.
4. Calibration quality usually matters more than using a larger YOLO model; prefer regions with mild perspective and good planarity, stable **FPS**, and a **fixed** camera.

## CSV columns

One row per frame per valid `track_id`:

`frame_index`, `timestamp_s`, `track_id`, `class_name`, `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`, `image_x`, `image_y`, `world_x_m`, `world_y_m`, `speed_kmh`

The last three columns are empty when homography is not used or not available.

## Tests

```bash
pytest
```

## Limitations

- **Homography** assumes a planar road; slope, crown, and vehicle motion violate the “ground point” assumption.
- Wrong or variable **FPS** breaks time derivatives; many streams and files have unreliable headers—use `--fps` when needed.
- **Box jitter** and **ID switches** show up as speed spikes; EMA and speed clamps help but do not remove them.
- **Moving cameras** break a static calibration.

Possible improvements: stronger tracking and trajectory filtering, gate-only speed (implemented), ego-motion estimation, multi-frame optimization.
