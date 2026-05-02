"""CLI entry for vehicle speed estimation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
import yaml

from speed_detector.calibration import HomographyCalibrator
from speed_detector.gate_speed import VirtualGateSpeedEstimator
from speed_detector.io import VideoSource
from speed_detector.speed import SpeedEstimator
from speed_detector.visualization import (
    draw_calibration_region,
    draw_fallback_banner,
    draw_vehicle_annotation,
    draw_virtual_gates,
)
from speed_detector.yolo_tracker import YOLOVehicleTracker, VehicleDetection

logger = logging.getLogger("speed_detector.cli")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _parse_source(raw: str) -> str | int:
    s = raw.strip()
    if s.isdigit():
        return int(s)
    return s


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ultralytics YOLO vehicle detection and speed (virtual gates or homography calibration)."
    )
    p.add_argument("--source", type=str, default=None, help="Video path, camera index, or RTSP/HTTP URL")
    p.add_argument("--model", type=str, default=None, help="YOLO weights path (overrides config)")
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--output-video", type=str, default=None, help="Annotated video output (.mp4)")
    p.add_argument("--output-csv", type=str, default=None, help="CSV output path")
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--iou", type=float, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--device", type=str, default=None, help="e.g. cpu, cuda:0; empty lets Ultralytics choose")
    p.add_argument("--tracker", type=str, default=None, help="Tracker config, default bytetrack.yaml")
    p.add_argument("--show", action="store_true", help="Show window; press q to quit")
    p.add_argument("--save-video", action="store_true", help="Write annotated frames to --output-video")
    p.add_argument("--fps", type=float, default=None, help="Override FPS when the source metadata is wrong")
    p.add_argument("--log-level", type=str, default="INFO", help="Log level: DEBUG, INFO, WARNING")
    return p


def _merged_virtual_gate_cfg(cfg: dict[str, Any]) -> dict[str, Any] | None:
    vg = cfg.get("virtual_gates")
    if not isinstance(vg, dict):
        return None
    out: dict[str, Any] = dict(vg)
    sp = cfg.get("speed")
    if isinstance(sp, dict):
        for k in ("min_speed_kmh", "max_speed_kmh", "ema_alpha"):
            if k not in out and k in sp:
                out[k] = sp[k]
    return out


def _resolve_speed_mode(cfg: dict[str, Any], *, has_cal: bool, gate: VirtualGateSpeedEstimator | None) -> Literal["none", "homography", "virtual_gate"]:
    raw = str(cfg.get("speed_method") or "auto").strip().lower()
    if raw == "virtual_gate":
        if gate is None:
            logger.error("speed_method=virtual_gate but virtual_gates is missing or invalid.")
            sys.exit(1)
        return "virtual_gate"
    if raw == "homography":
        if not has_cal:
            logger.error("speed_method=homography but calibration is missing or invalid.")
            sys.exit(1)
        return "homography"
    if raw == "none":
        return "none"
    if raw != "auto":
        logger.warning("Unknown speed_method=%r; treating as auto.", raw)
    if gate is not None:
        return "virtual_gate"
    if has_cal:
        return "homography"
    return "none"


def _merge_config(cli: argparse.Namespace, file_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(file_cfg)
    if cli.source is not None:
        cfg["source"] = cli.source
    if cli.model is not None:
        cfg["model_path"] = cli.model
    if cli.conf is not None:
        cfg.setdefault("detect", {})["conf"] = cli.conf
    if cli.iou is not None:
        cfg.setdefault("detect", {})["iou"] = cli.iou
    if cli.imgsz is not None:
        cfg.setdefault("detect", {})["imgsz"] = cli.imgsz
    if cli.device is not None:
        cfg["device"] = cli.device
    if cli.tracker is not None:
        cfg["tracker"] = cli.tracker
    if cli.fps is not None:
        cfg["fps"] = cli.fps
    if cli.output_video is not None:
        cfg["output_video"] = cli.output_video
    if cli.output_csv is not None:
        cfg["output_csv"] = cli.output_csv
    return cfg


def run_pipeline(cfg: dict[str, Any], *, show: bool, save_video: bool) -> None:
    source_raw = cfg.get("source")
    if not source_raw:
        logger.error("No video source: set source in config or pass --source.")
        sys.exit(1)
    source = _parse_source(str(source_raw))

    model_path = cfg.get("model_path") or "yolo26n.pt"
    detect = cfg.get("detect") or {}
    conf = float(detect.get("conf", 0.25))
    iou = float(detect.get("iou", 0.45))
    imgsz = int(detect.get("imgsz", 640))
    device = cfg.get("device")
    tracker = cfg.get("tracker") or "bytetrack.yaml"
    fps_override = cfg.get("fps")
    if fps_override is not None:
        fps_override = float(fps_override)

    calib_dict = cfg.get("calibration")
    calibrator = HomographyCalibrator.from_config(calib_dict if isinstance(calib_dict, dict) else None)
    has_cal = calibrator is not None and calibrator.is_valid

    vg_merged = _merged_virtual_gate_cfg(cfg)
    gate_estimator = VirtualGateSpeedEstimator.from_config(vg_merged)
    speed_mode = _resolve_speed_mode(cfg, has_cal=has_cal, gate=gate_estimator)

    speed_cfg = cfg.get("speed") or {}
    window_size = int(speed_cfg.get("window_size", 10))
    min_kmh = float(speed_cfg.get("min_speed_kmh", 2))
    max_kmh = float(speed_cfg.get("max_speed_kmh", 180))
    ema_alpha = float(speed_cfg.get("ema_alpha", 0.35))
    min_window_s = float(speed_cfg.get("min_window_duration_s", 0.08))
    homography_speed: SpeedEstimator | None = None
    if speed_mode == "homography" and has_cal and calibrator is not None:
        homography_speed = SpeedEstimator(
            window_size=window_size,
            min_speed_kmh=min_kmh,
            max_speed_kmh=max_kmh,
            ema_alpha=ema_alpha,
            min_window_duration_s=min_window_s,
        )
    if speed_mode == "virtual_gate":
        logger.info("Speed mode: virtual gates, distance_m=%s", vg_merged.get("distance_m") if vg_merged else "?")
    elif speed_mode == "homography":
        logger.info("Speed mode: homography world plane + windowed regression")
    else:
        logger.warning(
            "Speed disabled: no valid virtual_gates and no calibration. "
            "Configure virtual_gates and/or calibration."
        )

    video = VideoSource(source, fps_override=fps_override)
    video.open()
    fps = video.fps

    out_video_path = cfg.get("output_video")
    out_csv_path = cfg.get("output_csv") or "speeds.csv"

    writer: cv2.VideoWriter | None = None
    if save_video:
        if not out_video_path:
            out_video_path = "annotated.mp4"
            logger.info("output_video not set; writing to %s", out_video_path)
        w, h = video.frame_size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w, h))
        if not writer.isOpened():
            logger.error("Cannot open video writer: %s", out_video_path)
            sys.exit(1)

    tracker_engine = YOLOVehicleTracker(
        model_path,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device if device else None,
        tracker=tracker,
    )

    csv_rows: list[dict[str, Any]] = []

    try:
        tqdm_mod = None
        try:
            from tqdm import tqdm

            tqdm_mod = tqdm
        except ImportError:
            pass

        frame_iter = video.read_frames()
        if tqdm_mod is not None:
            # tqdm without total when frame count is unknown
            frame_iter = tqdm_mod(frame_iter, unit="fr", desc="frames")

        has_speed_display = speed_mode in ("homography", "virtual_gate")

        for frame_index, frame in frame_iter:
            ts = frame_index / fps if fps > 0 else 0.0
            if speed_mode == "none":
                draw_fallback_banner(frame, "NO SPEED — detection + track only")
            elif speed_mode == "virtual_gate":
                draw_fallback_banner(frame, "VIRTUAL GATE SPEED")

            dets: list[VehicleDetection] = tracker_engine.track_frame(frame)

            for det in dets:
                x1, y1, x2, y2 = det.bbox_xyxy
                ix = (x1 + x2) / 2.0
                iy = y2
                xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)

                world_x_m: float | str = ""
                world_y_m: float | str = ""
                speed_kmh: float | str = ""
                speed_for_draw: float | None = None
                world_xy: tuple[float, float] | None = None
                if has_cal and calibrator is not None:
                    try:
                        world_xy = calibrator.image_to_world((ix, iy))
                        world_x_m, world_y_m = world_xy
                    except Exception as e:
                        logger.debug("image_to_world: %s", e)

                if det.track_id is not None:
                    try:
                        if speed_mode == "homography" and homography_speed is not None and world_xy is not None:
                            speed_for_draw = homography_speed.update(det.track_id, world_xy, ts)
                        elif speed_mode == "virtual_gate" and gate_estimator is not None:
                            speed_for_draw = gate_estimator.update(det.track_id, (ix, iy), ts)
                    except Exception as e:
                        logger.debug("Speed update failed track=%s: %s", det.track_id, e)
                    if speed_for_draw is not None:
                        speed_kmh = speed_for_draw

                draw_vehicle_annotation(
                    frame,
                    xi1,
                    yi1,
                    xi2,
                    yi2,
                    det.class_name,
                    det.track_id,
                    speed_for_draw,
                    has_speed=has_speed_display,
                )

                if det.track_id is not None:
                    csv_rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_s": ts,
                            "track_id": det.track_id,
                            "class_name": det.class_name,
                            "bbox_x1": x1,
                            "bbox_y1": y1,
                            "bbox_x2": x2,
                            "bbox_y2": y2,
                            "image_x": ix,
                            "image_y": iy,
                            "world_x_m": world_x_m,
                            "world_y_m": world_y_m,
                            "speed_kmh": speed_kmh,
                        }
                    )

            draw_calibration_region(frame, calibrator)
            if speed_mode == "virtual_gate" and gate_estimator is not None:
                draw_virtual_gates(
                    frame,
                    ((gate_estimator.l1x1, gate_estimator.l1y1), (gate_estimator.l1x2, gate_estimator.l1y2)),
                    ((gate_estimator.l2x1, gate_estimator.l2y1), (gate_estimator.l2x2, gate_estimator.l2y2)),
                )

            if show:
                cv2.imshow("speed_detector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Quit requested (q).")
                    break

            if writer is not None:
                writer.write(frame)

    finally:
        video.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    df = pd.DataFrame(csv_rows)
    df.to_csv(out_csv_path, index=False)
    logger.info("Wrote CSV: %s (%d rows)", out_csv_path, len(csv_rows))


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    file_cfg: dict[str, Any] = {}
    if args.config:
        p = Path(args.config)
        if not p.is_file():
            logger.error("Config file not found: %s", p)
            sys.exit(1)
        file_cfg = _load_yaml(p)
    cfg = _merge_config(args, file_cfg)
    run_pipeline(cfg, show=args.show, save_video=args.save_video)


if __name__ == "__main__":
    main()
