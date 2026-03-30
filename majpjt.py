"""
Advanced ADAS - Pedestrian & Vehicle Safety System
===================================================
Modes:
  1. Upload & Process Video  -- process a video file with ADAS overlays
  2. Real-Time Webcam        -- live ADAS from your camera
  3. Traffic Simulation      -- drive a virtual car in simulated traffic
     with perspective 3D road, day/night cycle, weather effects,
     dashboard instrument cluster, mini-map, traffic lights, and
     full ADAS integration (FCW, LDW, pedestrian warnings).

Features:
  - YOLOv8 object detection + ByteTrack tracking
  - Kalman-filter trajectory prediction
  - Forward Collision Warning (FCW)
  - Lane Detection (Canny + Hough)
  - Lane Departure Warning (LDW)
  - Monocular distance estimation
  - Relative speed estimation
  - Professional HUD dashboard
  - Perspective-projected traffic simulation
  - Day/night cycle with headlights
  - Weather system (clear, rain, fog, night)
  - Dashboard gauges (speedometer, tachometer, fuel)
  - Mini-map with vehicle positions
  - Traffic signal system
  - Turn signals & brake lights
  - AI traffic with realistic behaviour

Works on Windows (CUDA), macOS M4 (MPS), and CPU.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================================
#  Configuration
# ============================================================================
DEFAULT_CONFIG = {
    # Model
    "model_path": "best.pt",
    "video_path": None,
    "output_path": "output_adas.mp4",
    "conf_threshold": 0.35,

    # Collision prediction
    "danger_proximity": 250,
    "prediction_time": 0.8,
    "collision_threshold": 60,
    "min_movement_speed": 0.8,

    # FCW thresholds (estimated metres)
    "fcw_danger_dist": 8.0,
    "fcw_warning_dist": 20.0,

    # Lane detection
    "lane_roi_top_ratio": 0.58,
    "lane_hough_threshold": 40,
    "lane_min_line_len": 40,
    "lane_max_line_gap": 150,
    "lane_smoothing": 8,

    # LDW
    "ldw_margin": 0.08,

    # Camera intrinsics
    "focal_length_px": 800,
    "avg_vehicle_width_m": 1.8,

    # Display
    "flash_interval": 8,
    "max_stale_frames": 60,
    "speed_history": 10,
}

CLASS_PEDESTRIAN = 0
CLASS_VEHICLE = 1

# Colour palette
COL_GREEN   = (0, 200, 0)
COL_YELLOW  = (0, 230, 255)
COL_ORANGE  = (0, 165, 255)
COL_RED     = (0, 0, 255)
COL_CYAN    = (255, 220, 0)
COL_WHITE   = (255, 255, 255)
COL_BLACK   = (0, 0, 0)
COL_LANE    = (255, 180, 0)
COL_LANE_WARN = (0, 0, 255)
COL_BLUE    = (255, 140, 0)
COL_GRAY    = (140, 140, 140)
COL_DARK_GRAY = (60, 60, 60)


# ============================================================================
#  Kalman Filter Helper
# ============================================================================
def create_kalman_filter(cx: float, cy: float) -> cv2.KalmanFilter:
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0],
         [0, 1, 0, 1],
         [0, 0, 1, 0],
         [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array(
        [[1, 0, 0, 0],
         [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    kf.statePost = np.array([cx, cy, 0, 0], dtype=np.float32)
    return kf


# ============================================================================
#  Lane Detector (pure OpenCV - no extra model)
# ============================================================================
class LaneDetector:
    """Canny + Hough lane detector with temporal smoothing."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.left_history = deque(maxlen=cfg["lane_smoothing"])
        self.right_history = deque(maxlen=cfg["lane_smoothing"])
        self._cached_left = None
        self._cached_right = None

    def detect(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        roi_top = int(h * self.cfg["lane_roi_top_ratio"])

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        mask = np.zeros_like(edges)
        poly = np.array([[
            (int(w * 0.05), h),
            (int(w * 0.42), roi_top),
            (int(w * 0.58), roi_top),
            (int(w * 0.95), h),
        ]], np.int32)
        cv2.fillPoly(mask, poly, 255)
        masked = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            masked, rho=1, theta=np.pi / 180,
            threshold=self.cfg["lane_hough_threshold"],
            minLineLength=self.cfg["lane_min_line_len"],
            maxLineGap=self.cfg["lane_max_line_gap"])

        left_fits, right_fits = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.3:
                    continue
                length = math.hypot(x2 - x1, y2 - y1)
                if slope < 0:
                    left_fits.append((slope, y1 - slope * x1, length))
                else:
                    right_fits.append((slope, y1 - slope * x1, length))

        left_line = self._average_line(left_fits, h, roi_top, self.left_history)
        right_line = self._average_line(right_fits, h, roi_top, self.right_history)

        if left_line is not None:
            self._cached_left = left_line
        else:
            left_line = self._cached_left
        if right_line is not None:
            self._cached_right = right_line
        else:
            right_line = self._cached_right

        departure = None
        cx_frame = w / 2.0
        if left_line and right_line:
            lx = left_line[1][0]
            rx = right_line[1][0]
            lane_center = (lx + rx) / 2.0
            offset = cx_frame - lane_center
            lane_width = rx - lx
            if lane_width > 50:
                if offset > lane_width * 0.30:
                    departure = "left"
                elif offset < -lane_width * 0.30:
                    departure = "right"

        return left_line, right_line, departure

    @staticmethod
    def _average_line(fits, h, roi_top, history):
        if not fits:
            return None
        total_w = sum(f[2] for f in fits)
        if total_w == 0:
            return None
        avg_slope = sum(f[0] * f[2] for f in fits) / total_w
        avg_inter = sum(f[1] * f[2] for f in fits) / total_w
        if abs(avg_slope) < 1e-6:
            return None
        history.append((avg_slope, avg_inter))
        sm = np.mean(history, axis=0)
        slope, intercept = sm
        if abs(slope) < 1e-6:
            return None
        y1 = roi_top
        y2 = h
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return ((x1, y1), (x2, y2))

    def draw(self, frame: np.ndarray, left_line, right_line, departure):
        overlay = frame.copy()
        col_l = COL_LANE_WARN if departure == "left" else COL_LANE
        col_r = COL_LANE_WARN if departure == "right" else COL_LANE
        if left_line:
            cv2.line(overlay, left_line[0], left_line[1], col_l, 4)
        if right_line:
            cv2.line(overlay, right_line[0], right_line[1], col_r, 4)
        if left_line and right_line:
            pts = np.array([
                left_line[0], right_line[0],
                right_line[1], left_line[1]], np.int32)
            lane_col = (0, 60, 180) if departure else (0, 120, 0)
            cv2.fillPoly(overlay, [pts], lane_col)
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        else:
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        return frame


# ============================================================================
#  Distance Estimator (monocular - bbox-width method)
# ============================================================================
class DistanceEstimator:
    def __init__(self, focal_px: float, avg_width_m: float):
        self.focal = focal_px
        self.real_w = avg_width_m

    def estimate(self, box) -> float:
        bbox_w = box[2] - box[0]
        if bbox_w < 10:
            return 999.0
        return (self.real_w * self.focal) / bbox_w


# ============================================================================
#  Speed Estimator
# ============================================================================
class SpeedEstimator:
    def __init__(self, history_len: int = 10):
        self.histories: dict[int, deque] = {}
        self.history_len = history_len

    def update(self, tid: int, vel_px: float, dist_m: float, fps: float):
        if tid not in self.histories:
            self.histories[tid] = deque(maxlen=self.history_len)
        if dist_m < 1:
            dist_m = 1
        m_per_px = dist_m / 800.0
        speed_ms = vel_px * fps * m_per_px
        speed_kmh = abs(speed_ms) * 3.6
        self.histories[tid].append(speed_kmh)

    def get(self, tid: int) -> float:
        if tid not in self.histories or len(self.histories[tid]) == 0:
            return 0.0
        return float(np.mean(self.histories[tid]))

    def purge(self, tid: int):
        self.histories.pop(tid, None)


# ============================================================================
#  HUD Renderer
# ============================================================================
class HUD:
    """Draws professional dashboard overlay on the frame."""

    @staticmethod
    def draw_top_bar(frame, warnings: list[str]):
        h, w = frame.shape[:2]
        bar_h = 48
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), COL_BLACK, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, "ADAS", (12, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COL_CYAN, 2)
        x_offset = 100
        for label, active, col in [
            ("FCW", "FCW" in warnings, COL_RED),
            ("LDW", "LDW" in warnings, COL_ORANGE),
            ("PED", "PED" in warnings, COL_RED),
        ]:
            dot_col = col if active else (80, 80, 80)
            cv2.circle(frame, (x_offset, 24), 8, dot_col, -1)
            cv2.putText(frame, label, (x_offset + 14, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)
            x_offset += 80

        if warnings:
            msg = " | ".join(warnings)
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.putText(frame, msg, (w - tw - 12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL_RED, 2)

    @staticmethod
    def draw_bottom_panel(frame, info_items: list[tuple[str, str]]):
        h, w = frame.shape[:2]
        panel_h = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), COL_BLACK, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        x = 15
        for label, value in info_items:
            text = f"{label}: {value}"
            cv2.putText(frame, text, (x, h - 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_WHITE, 1)
            x += len(text) * 11 + 20

    @staticmethod
    def draw_vehicle_info(frame, box, dist_m: float, speed_kmh: float,
                          severity: str):
        x1, y1, x2, y2 = box
        if severity == "danger":
            col = COL_RED
        elif severity == "warning":
            col = COL_ORANGE
        else:
            col = COL_GREEN

        label = f"{dist_m:.1f}m"
        if speed_kmh > 2:
            label += f" | {speed_kmh:.0f}km/h"
        cx = (x1 + x2) // 2
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (cx - tw // 2 - 3, y2 + 2),
                      (cx + tw // 2 + 3, y2 + th + 8), col, -1)
        cv2.putText(frame, label, (cx - tw // 2, y2 + th + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)

        corner = max(15, (x2 - x1) // 5)
        for (cx_, cy_), dx, dy in [
            ((x1, y1), 1, 1), ((x2, y1), -1, 1),
            ((x1, y2), 1, -1), ((x2, y2), -1, -1),
        ]:
            cv2.line(frame, (cx_, cy_), (cx_ + dx * corner, cy_), col, 2)
            cv2.line(frame, (cx_, cy_), (cx_, cy_ + dy * corner), col, 2)

    @staticmethod
    def draw_alert_banner(frame, text: str, colour):
        h, w = frame.shape[:2]
        overlay = frame.copy()
        bh = 50
        y_start = h // 2 - bh // 2
        cv2.rectangle(overlay, (0, y_start), (w, y_start + bh), colour, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        cv2.putText(frame, text, ((w - tw) // 2, y_start + bh // 2 + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, COL_WHITE, 3)

    @staticmethod
    def draw_pedestrian_danger(frame, box, flash_on: bool):
        if not flash_on:
            return
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), COL_RED, 4)
        label = "!! DANGER - PEDESTRIAN !!"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 12), (x1 + tw + 6, y1),
                      COL_RED, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COL_WHITE, 2)


# ============================================================================
#  Main ADAS System
# ============================================================================
class AdvancedADAS:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = YOLO(cfg["model_path"])
        self.kalman_filters: dict[int, cv2.KalmanFilter] = {}
        self.last_seen: dict[int, int] = {}
        self.frame_count = 0
        self.fps = 30

        self.lane_detector = LaneDetector(cfg)
        self.dist_estimator = DistanceEstimator(
            cfg["focal_length_px"], cfg["avg_vehicle_width_m"])
        self.speed_estimator = SpeedEstimator(cfg["speed_history"])
        self.hud = HUD()

        self.prev_time = time.time()
        self.display_fps = 0.0

    def run(self):
        src = self.cfg["video_path"] if self.cfg["video_path"] else 0
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video source: {src}")
            sys.exit(1)

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        self.frames_to_predict = int(self.fps * self.cfg["prediction_time"])

        out = cv2.VideoWriter(
            self.cfg["output_path"],
            cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))

        print()
        print("=" * 60)
        print("  Advanced ADAS - Pedestrian & Vehicle Safety System")
        print("-" * 60)
        print(f"  Source   : {'webcam' if src == 0 else src}")
        print(f"  Model    : {self.cfg['model_path']}")
        print(f"  Res      : {w}x{h} @ {self.fps}fps")
        print(f"  Features : FCW | LDW | Lane Detect | Distance | Speed")
        print("=" * 60)
        print()

        try:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                self.frame_count += 1
                annotated = self._process_frame(frame)
                out.write(annotated)
                cv2.imshow("Advanced ADAS", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            out.release()
            cv2.destroyAllWindows()
            print(f"[INFO] Processed {self.frame_count} frames -> {self.cfg['output_path']}")

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        h_frame, w_frame = frame.shape[:2]

        now = time.time()
        dt = now - self.prev_time
        if dt > 0:
            self.display_fps = 0.9 * self.display_fps + 0.1 * (1.0 / dt)
        self.prev_time = now

        left_lane, right_lane, departure = self.lane_detector.detect(frame)
        frame = self.lane_detector.draw(frame, left_lane, right_lane, departure)

        results = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=cfg["conf_threshold"], verbose=False)

        warnings = []
        active_alerts = []
        closest_vehicle_dist = 999.0

        has_detections = (results[0].boxes.id is not None)
        pedestrians, vehicles = [], []

        if has_detections:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

            for tid in list(self.kalman_filters):
                self.kalman_filters[tid].predict()

            for box, tid, cid in zip(boxes, track_ids, class_ids):
                cx = (box[0] + box[2]) / 2.0
                cy = (box[1] + box[3]) / 2.0
                self.last_seen[tid] = self.frame_count

                if tid not in self.kalman_filters:
                    self.kalman_filters[tid] = create_kalman_filter(cx, cy)
                self.kalman_filters[tid].correct(
                    np.array([cx, cy], dtype=np.float32))

                entry = {"box": box, "id": tid, "cx": cx, "cy": cy}
                if cid == CLASS_PEDESTRIAN:
                    pedestrians.append(entry)
                elif cid == CLASS_VEHICLE:
                    vehicles.append(entry)

            self._purge_stale_filters()

            frame = results[0].plot(img=frame)

            for v in vehicles:
                dist = self.dist_estimator.estimate(v["box"])
                kf = self.kalman_filters.get(v["id"])
                vel_mag = 0.0
                if kf is not None:
                    vel = kf.statePost[2:].flatten()
                    vel_mag = np.linalg.norm(vel)
                    self.speed_estimator.update(v["id"], vel_mag, dist, self.fps)
                speed_kmh = self.speed_estimator.get(v["id"])

                vx_center = (v["box"][0] + v["box"][2]) / 2.0
                in_ego = (w_frame * 0.25 < vx_center < w_frame * 0.75)

                severity = "safe"
                if in_ego:
                    if dist < closest_vehicle_dist:
                        closest_vehicle_dist = dist
                    if dist < cfg["fcw_danger_dist"]:
                        severity = "danger"
                    elif dist < cfg["fcw_warning_dist"]:
                        severity = "warning"

                self.hud.draw_vehicle_info(frame, v["box"], dist,
                                           speed_kmh, severity)

            if closest_vehicle_dist < cfg["fcw_danger_dist"]:
                warnings.append("FCW")
                active_alerts.append(("BRAKE! COLLISION RISK", COL_RED))
            elif closest_vehicle_dist < cfg["fcw_warning_dist"]:
                warnings.append("FCW")

            endangered_ids = self._find_endangered(pedestrians, vehicles)
            if endangered_ids:
                warnings.append("PED")

            flash_on = (self.frame_count // cfg["flash_interval"]) % 2 == 0
            for p in pedestrians:
                if p["id"] in endangered_ids:
                    self.hud.draw_pedestrian_danger(frame, p["box"], flash_on)

        if departure:
            warnings.append("LDW")
            if not active_alerts:
                direction = "LEFT" if departure == "left" else "RIGHT"
                active_alerts.append(
                    (f"LANE DEPARTURE - {direction}", COL_ORANGE))

        self.hud.draw_top_bar(frame, warnings)

        info = [
            ("FPS", f"{self.display_fps:.0f}"),
            ("Vehicles", f"{len(vehicles)}"),
            ("Pedestrians", f"{len(pedestrians)}"),
            ("Closest", f"{closest_vehicle_dist:.1f}m"
                if closest_vehicle_dist < 900 else "---"),
            ("Lane", departure.upper() if departure else "OK"),
        ]
        self.hud.draw_bottom_panel(frame, info)

        if active_alerts and (self.frame_count // 6) % 2 == 0:
            text, col = active_alerts[0]
            self.hud.draw_alert_banner(frame, text, col)

        return frame

    def _find_endangered(self, pedestrians, vehicles) -> set:
        cfg = self.cfg
        endangered = set()
        if not pedestrians or not vehicles:
            return endangered

        for p in pedestrians:
            kf_p = self.kalman_filters.get(p["id"])
            if kf_p is None:
                continue
            p_pos = kf_p.statePost[:2].flatten()
            p_vel = kf_p.statePost[2:].flatten()
            if np.linalg.norm(p_vel) < cfg["min_movement_speed"]:
                continue

            for v in vehicles:
                kf_v = self.kalman_filters.get(v["id"])
                if kf_v is None:
                    continue
                v_pos = kf_v.statePost[:2].flatten()
                v_vel = kf_v.statePost[2:].flatten()

                if np.linalg.norm(p_pos - v_pos) > cfg["danger_proximity"]:
                    continue
                p_fut = p_pos + p_vel * self.frames_to_predict
                v_fut = v_pos + v_vel * self.frames_to_predict
                if np.linalg.norm(p_fut - v_fut) < cfg["collision_threshold"]:
                    endangered.add(p["id"])
        return endangered

    def _purge_stale_filters(self):
        stale = [
            tid for tid, last in self.last_seen.items()
            if self.frame_count - last > self.cfg["max_stale_frames"]
        ]
        for tid in stale:
            self.kalman_filters.pop(tid, None)
            self.last_seen.pop(tid, None)
            self.speed_estimator.purge(tid)


# ============================================================================
#  Advanced Traffic Simulation Engine
# ============================================================================
class TrafficSimulation:
    """Perspective-projected traffic simulation with full ADAS integration.

    Features:
      - Perspective 3D road rendering with vanishing point
      - Day/night cycle and weather effects (rain, fog)
      - AI traffic with realistic braking, acceleration, lane changes
      - Pedestrians with animated walking & crossing behaviour
      - Dashboard instrument cluster (speedometer, tachometer, fuel gauge)
      - Rear-view mirror with trailing traffic
      - Mini-map showing bird's-eye vehicle positions
      - Traffic signal system (red/yellow/green)
      - Turn signal & brake light indicators
      - Trajectory prediction overlay
      - Collision scoring / telemetry
      - Full ADAS HUD (FCW, LDW, pedestrian warnings)
    """

    def __init__(self, cfg: dict, model):
        self.cfg = cfg
        self.model = model
        self.W, self.H = 1280, 720
        self.fps = 30

        # ── Perspective road parameters ──
        self.vp_x = self.W // 2          # vanishing point X
        self.vp_y = int(self.H * 0.32)   # vanishing point Y (horizon)
        self.road_bottom_left = 80
        self.road_bottom_right = self.W - 80
        self.num_lanes = 4
        self.road_width_bottom = self.road_bottom_right - self.road_bottom_left

        # ── Ego vehicle ──
        self.ego_x = 0.0       # lateral position (lane-widths from center)
        self.ego_lane = 1      # current target lane (0-3)
        self.ego_speed = 60.0  # km/h
        self.ego_steer = 0.0   # lateral velocity
        self.ego_accel = 0.0
        self.ego_brake = False
        self.ego_turn_left = False
        self.ego_turn_right = False
        self.turn_signal_timer = 0

        # ── World state ──
        self.vehicles: list[dict] = []
        self.behind_vehicles: list[dict] = []
        self.pedestrians: list[dict] = []
        self.frame_count = 0
        self.total_distance_m = 0.0
        self.collision_count = 0
        self.close_call_count = 0

        # ── Weather & environment ──
        self.weather = "clear"
        self.time_of_day = 12.0          # 0-24 hours
        self.day_speed = 0.003           # hours per frame
        self.rain_drops: list[tuple] = []

        # ── Traffic signals ──
        self.signal_state = "green"
        self.signal_timer = 0
        self.signal_pos_m = 300.0
        self.signal_cycle = {"green": 300, "yellow": 90, "red": 200}

        # ── Dashboard ──
        self.rpm = 2000.0
        self.fuel = 0.85
        self.gear = 3
        self.odometer = 0.0

        # ── Camera ──
        self._cam_vp_x = self.vp_x        # shifted VP for camera pan

        # ── ADAS ──
        self.hud = HUD()
        self.prev_time = time.time()
        self.display_fps = 30.0

        # Spawn initial traffic
        for _ in range(10):
            self._spawn_vehicle()
        for _ in range(3):
            self._spawn_behind_vehicle()
        for _ in range(2):
            self._spawn_pedestrian()

    # ── Coordinate helpers ──
    def _world_to_screen(self, lane_offset: float, dist_m: float):
        """Convert world (lane_offset, distance) to screen (x, y, scale).
        Uses the camera-shifted vanishing point so the entire scene
        pans consistently when the ego vehicle steers.
        """
        near_d = 12.0
        dist_clamped = max(near_d, dist_m)
        t = near_d / dist_clamped  # 1.0 at near_d, → 0 at infinity

        sy = int(self.vp_y + (self.H - self.vp_y) * t)

        svp = self._cam_vp_x
        road_left = svp + (self.road_bottom_left - svp) * t
        road_right = svp + (self.road_bottom_right - svp) * t
        road_center = (road_left + road_right) / 2.0
        road_w = max(road_right - road_left, 1)
        lane_px = road_w / self.num_lanes

        sx = int(road_center + lane_offset * lane_px)

        scale = t
        return sx, sy, scale

    def _get_road_edges_at_y(self, y: int):
        if y <= self.vp_y:
            return self._cam_vp_x, self._cam_vp_x
        t = (y - self.vp_y) / max(1, self.H - self.vp_y)
        svp = self._cam_vp_x
        left = svp + (self.road_bottom_left - svp) * t
        right = svp + (self.road_bottom_right - svp) * t
        return int(left), int(right)

    # ── Spawners ──
    def _spawn_vehicle(self, dist_m=None):
        lane = random.randint(0, self.num_lanes - 1)
        lane_offset = (lane - (self.num_lanes - 1) / 2.0)
        if dist_m is None:
            dist_m = random.uniform(25, 200)
        speed_offset = random.uniform(-25, 35)
        w_m = random.choice([1.6, 1.8, 2.0])
        h_m = random.choice([3.5, 4.0, 4.5, 5.5])
        colours = [
            (200, 60, 60), (60, 60, 200), (60, 200, 60),
            (200, 200, 60), (200, 60, 200), (220, 220, 220),
            (40, 40, 40), (180, 100, 40), (100, 180, 220),
        ]
        colour = random.choice(colours)
        car_type = "truck" if h_m > 4.8 else "car"
        self.vehicles.append({
            "lane": lane,
            "lane_offset": lane_offset,
            "dist_m": dist_m,
            "speed": self.ego_speed + speed_offset,
            "target_speed": self.ego_speed + speed_offset,
            "w_m": w_m,
            "h_m": h_m,
            "colour": colour,
            "type": car_type,
            "braking": False,
            "lane_change_timer": 0,
            "lane_change_dir": 0,
            "blinker": 0,
        })

    def _spawn_behind_vehicle(self):
        lane = random.randint(0, self.num_lanes - 1)
        lane_offset = (lane - (self.num_lanes - 1) / 2.0)
        self.behind_vehicles.append({
            "lane": lane,
            "lane_offset": lane_offset,
            "dist_m": random.uniform(20, 100),
            "speed": self.ego_speed + random.uniform(-10, 15),
            "colour": (random.randint(80, 220),
                       random.randint(80, 220),
                       random.randint(80, 220)),
        })

    def _spawn_pedestrian(self):
        side = random.choice(["left", "right"])
        dist_m = random.uniform(30, 200)
        if side == "left":
            lane_offset = -(self.num_lanes / 2.0 + 0.5)
            vx = random.uniform(0.005, 0.015)
        else:
            lane_offset = (self.num_lanes / 2.0 + 0.5)
            vx = random.uniform(-0.015, -0.005)
        self.pedestrians.append({
            "lane_offset": lane_offset,
            "dist_m": dist_m,
            "vx": vx,
            "crossing": True,
            "walk_phase": random.uniform(0, math.pi * 2),
        })

    # ── Main loop ──
    def run(self):
        print()
        print("=" * 65)
        print("    ADAS Traffic Simulation - Advanced Mode")
        print("=" * 65)
        print()
        print("  Controls:")
        print("    W / UP         Accelerate")
        print("    S / DOWN       Brake")
        print("    A / LEFT       Steer left")
        print("    D / RIGHT      Steer right")
        print("    SPACE          Emergency brake")
        print("    C              Cycle weather (clear/rain/fog/night)")
        print("    T              Toggle time acceleration")
        print("    Q / ESC        Quit")
        print()
        print("  Instruments: Speedometer | Tachometer | Fuel | Mini-map")
        print("  ADAS: FCW | LDW | Pedestrian Warning | Traffic Signals")
        print("=" * 65)
        print()

        out = cv2.VideoWriter(
            self.cfg.get("output_path", "output_simulation.mp4"),
            cv2.VideoWriter_fourcc(*'mp4v'), self.fps,
            (self.W, self.H))

        fast_time = False

        try:
            while True:
                self.frame_count += 1
                frame = self._render_frame()
                out.write(frame)
                cv2.imshow("ADAS Traffic Simulation", frame)

                raw_key = cv2.waitKeyEx(int(1000 / self.fps))
                key = raw_key & 0xFF
                if key in (ord('q'), 27):
                    break

                # Controls (WASD + arrow keys)
                if key in (ord('w'), ord('W')) or raw_key == 2490368:
                    self.ego_accel = 2.0
                elif key in (ord('s'), ord('S')) or raw_key == 2621440:
                    self.ego_accel = -4.0
                    self.ego_brake = True
                elif key == 32:
                    self.ego_speed = max(self.ego_speed - 25, 0)
                    self.ego_brake = True
                elif key in (ord('a'), ord('A')) or raw_key == 2424832:
                    self.ego_steer = -0.08
                    self.ego_turn_left = True
                    self.ego_turn_right = False
                    self.turn_signal_timer = 45
                elif key in (ord('d'), ord('D')) or raw_key == 2555904:
                    self.ego_steer = 0.08
                    self.ego_turn_right = True
                    self.ego_turn_left = False
                    self.turn_signal_timer = 45
                elif key == ord('c'):
                    weathers = ["clear", "rain", "fog", "night"]
                    idx = weathers.index(self.weather)
                    self.weather = weathers[(idx + 1) % len(weathers)]
                elif key == ord('t'):
                    fast_time = not fast_time
                else:
                    self.ego_accel *= 0.5
                    self.ego_brake = False

                if self.turn_signal_timer > 0:
                    self.turn_signal_timer -= 1
                    if self.turn_signal_timer == 0:
                        self.ego_turn_left = False
                        self.ego_turn_right = False

                speed_mult = 10.0 if fast_time else 1.0
                self.time_of_day = (self.time_of_day +
                                    self.day_speed * speed_mult) % 24.0
        finally:
            out.release()
            cv2.destroyAllWindows()
            print(f"\n[INFO] Simulation ended after {self.frame_count} frames")
            print(f"  Distance: {self.total_distance_m / 1000:.1f} km")
            print(f"  Close calls: {self.close_call_count}")

    # ── Rendering pipeline ──
    def _render_frame(self):
        now = time.time()
        dt = now - self.prev_time
        if dt > 0:
            self.display_fps = 0.9 * self.display_fps + 0.1 / dt
        self.prev_time = now

        # Camera pan: shift vanishing point based on ego lateral position
        lane_px_bot = self.road_width_bottom / self.num_lanes
        self._cam_vp_x = int(self.vp_x - self.ego_x * lane_px_bot * 0.55)

        self._update_ego()
        self._update_traffic()
        self._update_pedestrians()
        self._update_signals()
        self._update_environment()

        if len(self.vehicles) < 10 and random.random() < 0.06:
            self._spawn_vehicle()
        if len(self.behind_vehicles) < 3 and random.random() < 0.03:
            self._spawn_behind_vehicle()
        if len(self.pedestrians) < 3 and random.random() < 0.008:
            self._spawn_pedestrian()

        frame = self._draw_sky()
        self._draw_environment(frame)
        self._draw_road(frame)
        self._draw_traffic_signal(frame)
        self._draw_traffic(frame)
        self._draw_pedestrians(frame)
        self._draw_ego_vehicle(frame)
        self._draw_weather_effects(frame)

        warnings, active_alerts, closest_dist = self._adas_analyse(frame)

        self._draw_dashboard(frame)
        self._draw_minimap(frame)
        self._draw_rear_mirror(frame)
        self._draw_turn_signals(frame)

        self.hud.draw_top_bar(frame, warnings)
        info = [
            ("FPS", f"{self.display_fps:.0f}"),
            ("Speed", f"{self.ego_speed:.0f} km/h"),
            ("Gear", f"{self.gear}"),
            ("Weather", self.weather.title()),
            ("Time", f"{int(self.time_of_day):02d}:"
                     f"{int((self.time_of_day % 1) * 60):02d}"),
            ("Closest", f"{closest_dist:.1f}m"
                if closest_dist < 900 else "---"),
        ]
        self.hud.draw_bottom_panel(frame, info)

        if active_alerts and (self.frame_count // 6) % 2 == 0:
            text, col = active_alerts[0]
            self.hud.draw_alert_banner(frame, text, col)

        self._draw_telemetry(frame)
        return frame

    # ── Physics ──
    def _update_ego(self):
        self.ego_speed += self.ego_accel * 0.3
        self.ego_speed = max(0, min(self.ego_speed, 200))
        self.ego_accel *= 0.85

        if self.ego_speed > 100:
            self.ego_speed -= (self.ego_speed - 100) * 0.002

        self.ego_x += self.ego_steer
        max_lateral = (self.num_lanes - 1) / 2.0 + 0.3
        self.ego_x = max(-max_lateral, min(self.ego_x, max_lateral))
        self.ego_steer *= 0.90
        # Gentle auto-centre when not actively steering
        if abs(self.ego_steer) < 0.005:
            self.ego_x *= 0.995

        self.ego_lane = int(max(0, min(self.num_lanes - 1,
            round(self.ego_x + (self.num_lanes - 1) / 2.0))))

        target_rpm = 800 + self.ego_speed * 40
        if self.ego_speed > 60:
            self.gear = min(6, int(self.ego_speed / 30) + 1)
            target_rpm = 1500 + (self.ego_speed % 30) * 120
        self.rpm += (target_rpm - self.rpm) * 0.1

        self.fuel = max(0.0, self.fuel - 0.000005 * max(1, self.ego_speed / 50))
        self.total_distance_m += self.ego_speed * (1000 / 3600) / self.fps
        self.odometer += self.ego_speed * (1000 / 3600) / self.fps

    def _update_traffic(self):
        to_remove = []
        for i, v in enumerate(self.vehicles):
            rel_speed_ms = (self.ego_speed - v["speed"]) * (1000 / 3600) / self.fps
            v["dist_m"] -= rel_speed_ms * 3

            v["braking"] = False
            for other in self.vehicles:
                if other is v:
                    continue
                if (other["lane"] == v["lane"] and
                    other["dist_m"] < v["dist_m"] and
                    v["dist_m"] - other["dist_m"] < 30):
                    v["speed"] = max(v["speed"] - 1.5, other["speed"] - 5)
                    v["braking"] = True
                    break

            if (self.signal_state == "red" and
                    self.signal_pos_m < v["dist_m"] < self.signal_pos_m + 50):
                v["speed"] = max(0, v["speed"] - 2)
                v["braking"] = True

            if not v["braking"]:
                v["speed"] += (v["target_speed"] - v["speed"]) * 0.02

            if v["lane_change_timer"] > 0:
                v["lane_change_timer"] -= 1
                v["lane_offset"] += v["lane_change_dir"] * 0.02
                if v["lane_change_timer"] == 0:
                    v["lane"] = max(0, min(self.num_lanes - 1,
                        v["lane"] + v["lane_change_dir"]))
                    v["lane_offset"] = v["lane"] - (self.num_lanes - 1) / 2.0
                    v["blinker"] = 0
            elif random.random() < 0.003:
                direction = random.choice([-1, 1])
                new_lane = v["lane"] + direction
                if 0 <= new_lane < self.num_lanes:
                    v["lane_change_timer"] = 50
                    v["lane_change_dir"] = direction
                    v["blinker"] = direction

            target_offset = v["lane"] - (self.num_lanes - 1) / 2.0
            if v["lane_change_timer"] == 0:
                v["lane_offset"] += (target_offset - v["lane_offset"]) * 0.06

            if v["dist_m"] < -30 or v["dist_m"] > 300:
                to_remove.append(i)

        for i in sorted(to_remove, reverse=True):
            self.vehicles.pop(i)

        for bv in self.behind_vehicles:
            rel_speed_ms = ((bv["speed"] - self.ego_speed) *
                            (1000 / 3600) / self.fps)
            bv["dist_m"] -= rel_speed_ms * 3

        self.behind_vehicles = [
            bv for bv in self.behind_vehicles if 5 < bv["dist_m"] < 150]

    def _update_pedestrians(self):
        to_remove = []
        for i, p in enumerate(self.pedestrians):
            rel_speed_ms = self.ego_speed * (1000 / 3600) / self.fps
            p["dist_m"] -= rel_speed_ms * 3
            p["lane_offset"] += p["vx"]
            p["walk_phase"] += 0.15

            if (p["dist_m"] < -20 or p["dist_m"] > 400 or
                    abs(p["lane_offset"]) > self.num_lanes / 2.0 + 3):
                to_remove.append(i)

        for i in sorted(to_remove, reverse=True):
            self.pedestrians.pop(i)

    def _update_signals(self):
        self.signal_timer += 1
        cycle_len = self.signal_cycle[self.signal_state]
        if self.signal_timer >= cycle_len:
            self.signal_timer = 0
            if self.signal_state == "green":
                self.signal_state = "yellow"
            elif self.signal_state == "yellow":
                self.signal_state = "red"
            else:
                self.signal_state = "green"

        self.signal_pos_m -= self.ego_speed * (1000 / 3600) / self.fps * 3
        if self.signal_pos_m < -30:
            self.signal_pos_m = random.uniform(250, 500)

    def _update_environment(self):
        if self.weather == "rain":
            for _ in range(15):
                self.rain_drops.append((
                    random.randint(0, self.W),
                    random.randint(-20, 0),
                    random.uniform(5, 15),
                    random.uniform(8, 18),
                ))
            new_drops = []
            for x, y, length, speed in self.rain_drops:
                ny = y + speed
                nx = x - speed * 0.3
                if ny < self.H:
                    new_drops.append((int(nx), int(ny), length, speed))
            self.rain_drops = new_drops[-500:]
        else:
            self.rain_drops = []

    # ── Scene drawing ──
    def _draw_sky(self) -> np.ndarray:
        frame = np.zeros((self.H, self.W, 3), dtype=np.uint8)
        hour = self.time_of_day
        is_night = hour >= 20 or hour < 5 or self.weather == "night"

        if 6 <= hour < 8:
            t = (hour - 6) / 2.0
            sky_top = self._lerp_colour((10, 10, 40), (200, 160, 120), t)
            sky_bot = self._lerp_colour((20, 15, 50), (250, 200, 150), t)
        elif 8 <= hour < 17:
            sky_top = (200, 160, 120)
            sky_bot = (250, 220, 180)
        elif 17 <= hour < 20:
            t = (hour - 17) / 3.0
            sky_top = self._lerp_colour((200, 160, 120), (50, 30, 100), t)
            sky_bot = self._lerp_colour((250, 200, 150), (180, 80, 40), t)
        else:
            sky_top = (10, 8, 30)
            sky_bot = (25, 15, 45)

        if self.weather == "night":
            sky_top = (10, 8, 30)
            sky_bot = (25, 15, 45)

        horizon = self.vp_y + 20
        if horizon > 0:
            t_arr = np.linspace(0.0, 1.0, horizon).reshape(-1, 1)
            sky_grad = ((1.0 - t_arr) * np.array(sky_top, dtype=np.float32)
                        + t_arr * np.array(sky_bot, dtype=np.float32)
                        ).astype(np.uint8)
            frame[:horizon, :] = sky_grad[:, np.newaxis, :]

        if is_night:
            rng = np.random.RandomState(42)
            for _ in range(80):
                sx = rng.randint(0, self.W)
                sy = rng.randint(0, max(1, horizon - 20))
                brightness = rng.randint(150, 255)
                twinkle = int(brightness * (0.7 + 0.3 * math.sin(
                    self.frame_count * 0.05 + sx)))
                cv2.circle(frame, (sx, sy), rng.choice([1, 1, 1, 2]),
                           (twinkle, twinkle, twinkle), -1)
            # Crescent moon
            cv2.circle(frame, (self.W - 150, 60), 30, (240, 240, 255), -1)
            cv2.circle(frame, (self.W - 140, 55), 28, sky_top, -1)

        return frame

    def _draw_environment(self, frame):
        horizon = self.vp_y + 20
        is_night = (self.time_of_day >= 20 or self.time_of_day < 5
                    or self.weather == "night")
        grass_col = (15, 35, 10) if is_night else (40, 100, 30)
        frame[horizon:, :] = grass_col

        # Distant hills
        for x in range(0, self.W, 3):
            h_offset = int(15 * math.sin(x * 0.008) +
                           10 * math.sin(x * 0.02))
            mountain_col = (20, 30, 15) if is_night else (70, 90, 60)
            cv2.line(frame, (x, horizon - h_offset), (x, horizon),
                     mountain_col, 3)

        # Roadside trees
        scroll = (self.frame_count * self.ego_speed * 0.02) % 200
        for i in range(12):
            base_x = int((i * 120 - scroll) % (self.W + 200) - 100)
            if base_x < self.road_bottom_left - 30:
                ty = horizon + 30
                tc = (10, 30, 8) if is_night else (20, 80 + (i * 17) % 40, 15)
                tk = (15, 25, 40) if is_night else (30, 50, 80)
                cv2.rectangle(frame, (base_x - 3, ty),
                              (base_x + 3, ty + 25), tk, -1)
                pts = np.array([(base_x, ty - 30),
                                (base_x - 18, ty + 5),
                                (base_x + 18, ty + 5)], np.int32)
                cv2.fillPoly(frame, [pts], tc)
            rx = self.W - base_x
            if rx > self.road_bottom_right + 30:
                ty = horizon + 30
                tc = (10, 30, 8) if is_night else (20, 80 + (i * 23) % 40, 15)
                tk = (15, 25, 40) if is_night else (30, 50, 80)
                cv2.rectangle(frame, (rx - 3, ty),
                              (rx + 3, ty + 25), tk, -1)
                pts = np.array([(rx, ty - 30),
                                (rx - 18, ty + 5),
                                (rx + 18, ty + 5)], np.int32)
                cv2.fillPoly(frame, [pts], tc)

    def _draw_road(self, frame):
        is_night = (self.time_of_day >= 20 or self.time_of_day < 5
                    or self.weather == "night")

        svp = self._cam_vp_x

        # Main road surface
        road_pts = np.array([
            [self.road_bottom_left, self.H],
            [svp - 2, self.vp_y],
            [svp + 2, self.vp_y],
            [self.road_bottom_right, self.H],
        ], np.int32)
        road_col = (30, 30, 30) if is_night else (55, 55, 55)
        cv2.fillPoly(frame, [road_pts], road_col)

        # Asphalt texture - subtle center strip
        center_pts = np.array([
            [self.road_bottom_left + int(self.road_width_bottom * 0.35), self.H],
            [svp - 1, self.vp_y],
            [svp + 1, self.vp_y],
            [self.road_bottom_right - int(self.road_width_bottom * 0.35), self.H],
        ], np.int32)
        center_col = (35, 35, 35) if is_night else (60, 60, 60)
        overlay_road = frame.copy()
        cv2.fillPoly(overlay_road, [center_pts], center_col)
        cv2.addWeighted(overlay_road, 0.3, frame, 0.7, 0, frame)

        # Edge lines (solid white)
        edge_col = (180, 180, 180) if is_night else COL_WHITE
        cv2.line(frame, (self.road_bottom_left, self.H),
                 (svp, self.vp_y), edge_col, 3)
        cv2.line(frame, (self.road_bottom_right, self.H),
                 (svp, self.vp_y), edge_col, 3)

        # Perspective dashed lane markings
        dash_world_len = 3.0
        gap_world_len = 4.0
        scroll_m = ((self.frame_count * self.ego_speed * 0.005)
                     % (dash_world_len + gap_world_len))

        for li in range(1, self.num_lanes):
            lane_fraction = li / self.num_lanes
            steps = 60
            points = []
            for s in range(steps + 1):
                t = s / steps
                y = int(self.H * (1 - t) + self.vp_y * t)
                left_x = self.road_bottom_left * (1 - t) + svp * t
                right_x = self.road_bottom_right * (1 - t) + svp * t
                x = int(left_x + (right_x - left_x) * lane_fraction)
                points.append((x, y))

            world_pos = -scroll_m
            for s in range(len(points) - 1):
                seg_len = 400.0 / steps
                in_dash = ((world_pos % (dash_world_len + gap_world_len))
                           < dash_world_len)
                if in_dash and points[s][1] > self.vp_y + 5:
                    thickness = max(1, int(3 * (1 - s / steps)))
                    cv2.line(frame, points[s], points[s + 1],
                             COL_YELLOW, thickness)
                world_pos += seg_len

        # Guardrails on both sides
        guardrail_col = (140, 140, 140) if is_night else (190, 190, 190)
        post_col = (90, 90, 90) if is_night else (130, 130, 130)
        for side in ["left", "right"]:
            for s in range(0, 40, 1):
                t = s / 40.0
                if t > 0.85:
                    continue
                y = int(self.H * (1 - t) + self.vp_y * t)
                edge_x = (self.road_bottom_left if side == "left"
                           else self.road_bottom_right)
                x = int(edge_x * (1 - t) + svp * t)
                offset = int(-18 * (1 - t)) if side == "left" else int(18 * (1 - t))
                pw = max(1, int(3 * (1 - t)))
                ph = max(2, int(12 * (1 - t)))
                # Post
                if s % 3 == 0:
                    cv2.rectangle(frame, (x + offset - pw // 2, y - ph),
                                  (x + offset + pw // 2, y), post_col, -1)
                # Horizontal rail
                if s < 39:
                    t2 = (s + 1) / 40.0
                    y2 = int(self.H * (1 - t2) + self.vp_y * t2)
                    x2 = int(edge_x * (1 - t2) + svp * t2)
                    offset2 = int(-18 * (1 - t2)) if side == "left" else int(18 * (1 - t2))
                    rail_y = y - int(ph * 0.6)
                    rail_y2 = y2 - int(max(2, int(12 * (1 - t2))) * 0.6)
                    cv2.line(frame, (x + offset, rail_y),
                             (x2 + offset2, rail_y2),
                             guardrail_col, max(1, int(2 * (1 - t))))

        # Shoulder rumble strips
        for side in ["left", "right"]:
            for s in range(0, 40, 2):
                t = s / 40.0
                y = int(self.H * (1 - t) + self.vp_y * t)
                edge_x = (self.road_bottom_left if side == "left"
                           else self.road_bottom_right)
                x = int(edge_x * (1 - t) + svp * t)
                offset = -5 if side == "left" else 5
                thickness = max(1, int(2 * (1 - t)))
                if (s + int(scroll_m * 2)) % 4 < 2:
                    strip_col = (120, 120, 120) if is_night else (200, 200, 200)
                    h_strip = max(1, int(8 * (1 - t)))
                    cv2.line(frame, (x + offset, y),
                             (x + offset, y + h_strip),
                             strip_col, thickness)

    def _draw_traffic_signal(self, frame):
        if self.signal_pos_m < 5 or self.signal_pos_m > 250:
            return

        near_d = 12.0
        t = near_d / max(near_d, self.signal_pos_m)
        if t < 0.04:
            return

        svp = self._cam_vp_x
        sy = int(self.vp_y + (self.H - self.vp_y) * t)
        road_right_at_y = svp + (self.road_bottom_right - svp) * t
        sx = int(road_right_at_y + 15 * t)
        scale = max(0.15, t)

        pole_h = int(60 * scale)
        pole_w = max(2, int(4 * scale))
        cv2.rectangle(frame, (sx - pole_w // 2, sy - pole_h),
                      (sx + pole_w // 2, sy), (60, 60, 60), -1)

        box_w = max(8, int(20 * scale))
        box_h = max(16, int(50 * scale))
        bx = sx - box_w // 2
        by = sy - pole_h - box_h
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h),
                      (30, 30, 30), -1)
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h),
                      (80, 80, 80), 1)

        r_size = max(2, int(6 * scale))
        cx = bx + box_w // 2
        spacing = box_h // 4

        red_col = (0, 0, 200) if self.signal_state == "red" else (0, 0, 50)
        yel_col = (0, 200, 200) if self.signal_state == "yellow" else (0, 50, 50)
        grn_col = (0, 200, 0) if self.signal_state == "green" else (0, 50, 0)

        cv2.circle(frame, (cx, by + spacing), r_size, red_col, -1)
        cv2.circle(frame, (cx, by + 2 * spacing), r_size, yel_col, -1)
        cv2.circle(frame, (cx, by + 3 * spacing), r_size, grn_col, -1)

    def _draw_traffic(self, frame):
        is_night = (self.time_of_day >= 20 or self.time_of_day < 5
                    or self.weather == "night")

        sorted_vehicles = sorted(self.vehicles, key=lambda v: -v["dist_m"])

        for v in sorted_vehicles:
            if v["dist_m"] < 8 or v["dist_m"] > 250:
                continue

            sx, sy, scale = self._world_to_screen(
                v["lane_offset"], v["dist_m"])

            # Size proportional to lane width at this screen position
            screen_t = max(0.01, (sy - self.vp_y) / max(1, self.H - self.vp_y))
            lane_w = self.road_width_bottom * screen_t / self.num_lanes
            vw = max(8, int(lane_w * 0.55))
            if v["type"] == "truck":
                vh = max(12, int(vw * 1.35))
            else:
                vh = max(10, int(vw * 0.85))

            x1 = sx - vw // 2
            y1 = sy - vh
            x2 = sx + vw // 2
            y2 = sy

            if y2 < self.vp_y + 3 or y1 > self.H or x2 < 0 or x1 > self.W:
                continue

            col = v["colour"]
            dark_col = tuple(max(0, c - 50) for c in col)
            light_col = tuple(min(255, c + 30) for c in col)

            # Ground shadow (ellipse - no overlay copy needed)
            if scale > 0.06:
                sh_h = max(2, int(5 * scale))
                cv2.ellipse(frame, (sx, y2 + sh_h // 2),
                            (vw // 2 + 2, sh_h), 0, 0, 360,
                            (25, 25, 25), -1)

            # Body trapezoid (wider at bottom for 3D effect)
            taper = max(1, int(vw * 0.08))
            body_pts = np.array([
                [x1, y2],
                [x1 + taper, y1],
                [x2 - taper, y1],
                [x2, y2],
            ], np.int32)
            cv2.fillPoly(frame, [body_pts], col)

            # Left side panel (darker for 3D depth)
            side_w = max(1, int(vw * 0.18))
            side_pts = np.array([
                [x1, y2],
                [x1 + taper, y1],
                [x1 + taper + side_w, y1],
                [x1 + side_w, y2],
            ], np.int32)
            cv2.fillPoly(frame, [side_pts], dark_col)

            # Roof highlight (lighter top strip)
            roof_m = max(1, int(vw * 0.15))
            roof_h = max(1, int(vh * 0.10))
            cv2.rectangle(frame, (x1 + taper + roof_m, y1),
                          (x2 - taper - roof_m, y1 + roof_h), light_col, -1)

            # Cabin / windshield (trapezoid glass)
            ws_m = max(1, int(vw * 0.10))
            ws_top = y1 + roof_h
            ws_h = max(2, int(vh * 0.25))
            glass_col = (140, 160, 180) if not is_night else (50, 60, 70)
            ws_pts = np.array([
                [x1 + taper + ws_m, ws_top],
                [x1 + taper + ws_m + max(1, int(3 * scale)), ws_top + ws_h],
                [x2 - taper - ws_m - max(1, int(3 * scale)), ws_top + ws_h],
                [x2 - taper - ws_m, ws_top],
            ], np.int32)
            cv2.fillPoly(frame, [ws_pts], glass_col)

            # Outline
            cv2.polylines(frame, [body_pts], True,
                          (25, 25, 25), max(1, int(scale * 2.5)))

            # Bumper line
            bumper_h = max(1, int(4 * scale))
            cv2.rectangle(frame, (x1 + 1, y2 - bumper_h),
                          (x2 - 1, y2), (40, 40, 40), -1)

            # Tail-lights (always visible, brighter when braking)
            tl_r = max(2, int(5 * scale))
            tl_y = y2 - tl_r - 2
            if v["braking"] or v["speed"] < self.ego_speed - 5:
                tl_col = (0, 0, 255)
                tl_glow = max(tl_r + 1, int(tl_r * 1.6))
                cv2.circle(frame, (x1 + tl_r + 2, tl_y), tl_glow,
                           (0, 0, 180), -1)
                cv2.circle(frame, (x2 - tl_r - 2, tl_y), tl_glow,
                           (0, 0, 180), -1)
            else:
                tl_col = (0, 0, 120)
            cv2.circle(frame, (x1 + tl_r + 2, tl_y), tl_r, tl_col, -1)
            cv2.circle(frame, (x2 - tl_r - 2, tl_y), tl_r, tl_col, -1)

            # Headlights at night (bright circles, no full-frame alloc)
            if is_night:
                hl_r = max(2, int(5 * scale))
                cv2.circle(frame, (x1 + taper + hl_r + 1, y1 + hl_r + 1),
                           hl_r, (200, 255, 255), -1)
                cv2.circle(frame, (x2 - taper - hl_r - 1, y1 + hl_r + 1),
                           hl_r, (200, 255, 255), -1)

            # Turn signal blinker
            if v["blinker"] != 0 and (self.frame_count // 8) % 2 == 0:
                bs = max(2, int(5 * scale))
                blink_y = y2 - max(2, int(6 * scale))
                if v["blinker"] < 0:
                    cv2.circle(frame, (x1 + 2, blink_y), bs, COL_ORANGE, -1)
                else:
                    cv2.circle(frame, (x2 - 2, blink_y), bs, COL_ORANGE, -1)

            # Wheels (dark rectangles at bottom corners)
            if scale > 0.08:
                ww = max(3, int(7 * scale))
                wh = max(2, int(5 * scale))
                cv2.rectangle(frame, (x1, y2 - wh), (x1 + ww, y2),
                              (20, 20, 20), -1)
                cv2.rectangle(frame, (x2 - ww, y2 - wh), (x2, y2),
                              (20, 20, 20), -1)

    def _draw_pedestrians(self, frame):
        is_night = (self.time_of_day >= 20 or self.time_of_day < 5
                    or self.weather == "night")

        for p in self.pedestrians:
            if p["dist_m"] < 5 or p["dist_m"] > 300:
                continue

            sx, sy, scale = self._world_to_screen(
                p["lane_offset"], p["dist_m"])
            if sy < self.vp_y + 5 or sy > self.H:
                continue

            pw = max(4, int(20 * scale))
            ph = max(8, int(50 * scale))

            body_col = (30, 70, 120) if is_night else (50, 120, 200)
            cv2.rectangle(frame, (sx - pw // 2, sy - ph),
                          (sx + pw // 2, sy), body_col, -1)

            head_r = max(2, int(6 * scale))
            head_col = (100, 90, 80) if is_night else (180, 160, 140)
            cv2.circle(frame, (sx, sy - ph - head_r), head_r, head_col, -1)

            if scale > 0.15:
                leg_off = int(4 * scale * math.sin(p["walk_phase"]))
                leg_col = (20, 20, 20) if is_night else (40, 40, 40)
                leg_len = max(2, int(10 * scale))
                lw = max(1, int(2 * scale))
                cv2.line(frame, (sx, sy),
                         (sx - pw // 4 + leg_off, sy + leg_len),
                         leg_col, lw)
                cv2.line(frame, (sx, sy),
                         (sx + pw // 4 - leg_off, sy + leg_len),
                         leg_col, lw)

            if scale > 0.25:
                arm_off = int(3 * scale * math.sin(
                    p["walk_phase"] + math.pi / 2))
                arm_y = sy - int(ph * 0.6)
                lw = max(1, int(1.5 * scale))
                cv2.line(frame, (sx, arm_y),
                         (sx - pw + arm_off, arm_y + int(5 * scale)),
                         leg_col, lw)
                cv2.line(frame, (sx, arm_y),
                         (sx + pw - arm_off, arm_y + int(5 * scale)),
                         leg_col, lw)

    def _draw_ego_vehicle(self, frame):
        cx = self.W // 2
        hood_h = 70
        hood_top = self.H - hood_h

        # ── Hood (trapezoid with metallic gradient) ──
        hood_pts = np.array([
            [cx - 200, self.H],
            [cx - 130, hood_top],
            [cx + 130, hood_top],
            [cx + 200, self.H],
        ], np.int32)
        cv2.fillPoly(frame, [hood_pts], (130, 85, 28))
        # Hood highlight stripe
        hl_pts = np.array([
            [cx - 60, self.H - 5],
            [cx - 40, hood_top + 4],
            [cx + 40, hood_top + 4],
            [cx + 60, self.H - 5],
        ], np.int32)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [hl_pts], (170, 120, 50))
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        cv2.polylines(frame, [hood_pts], True, (70, 50, 15), 2)
        # Hood center seam
        cv2.line(frame, (cx, hood_top + 5), (cx, self.H - 8),
                 (110, 75, 20), 1)

        # ── Windshield frame (A-pillars) ──
        a_left = np.array([
            [cx - 130, hood_top], [cx - 135, hood_top - 2],
            [cx - 260, hood_top - 50], [cx - 250, hood_top - 50],
        ], np.int32)
        a_right = np.array([
            [cx + 130, hood_top], [cx + 135, hood_top - 2],
            [cx + 260, hood_top - 50], [cx + 250, hood_top - 50],
        ], np.int32)
        cv2.polylines(frame, [a_left], False, (50, 40, 15), 3)
        cv2.polylines(frame, [a_right], False, (50, 40, 15), 3)

        # ── Steering wheel ──
        steer_cx = cx + int(self.ego_steer * 25)
        steer_cy = self.H - 25
        steer_r = 32
        # Wheel rim
        angle_off = self.ego_steer * 45
        cv2.ellipse(frame, (steer_cx, steer_cy), (steer_r, int(steer_r * 0.55)),
                    0, 0, 360, (50, 40, 15), 3)
        cv2.ellipse(frame, (steer_cx, steer_cy), (steer_r, int(steer_r * 0.55)),
                    0, 0, 360, (80, 65, 30), 2)
        # Spokes
        for sp_angle in [-30 + angle_off, 90 + angle_off, 210 + angle_off]:
            rad = math.radians(sp_angle)
            sp_x = int(steer_cx + steer_r * 0.7 * math.cos(rad))
            sp_y = int(steer_cy + steer_r * 0.35 * math.sin(rad))
            cv2.line(frame, (steer_cx, steer_cy), (sp_x, sp_y),
                     (60, 50, 20), 2)
        # Hub
        cv2.circle(frame, (steer_cx, steer_cy), 6, (70, 55, 25), -1)

        # ── Side mirrors ──
        for side in (-1, 1):
            msx = cx + side * 195
            msy = hood_top + 8
            mir_pts = np.array([
                [msx, msy], [msx + side * 18, msy + 3],
                [msx + side * 18, msy + 22], [msx, msy + 20],
            ], np.int32)
            cv2.fillPoly(frame, [mir_pts], (80, 60, 20))
            cv2.rectangle(frame, (min(msx, msx + side * 17) + 1, msy + 2),
                          (max(msx, msx + side * 17) - 1, msy + 19),
                          (100, 120, 140), -1)

        # ── Dashboard indicators ──
        if abs(self.ego_steer) > 0.02:
            indicator = "<<< LEFT" if self.ego_steer < 0 else "RIGHT >>>"
            blink = (self.frame_count // 8) % 2 == 0
            if blink:
                col = (0, 200, 255)  # amber
                cv2.putText(frame, indicator,
                            (cx - 50, hood_top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                # Arrow on corresponding side
                arr_x = cx - 170 if self.ego_steer < 0 else cx + 120
                cv2.arrowedLine(frame,
                                (arr_x + 30 * (1 if self.ego_steer < 0 else -1),
                                 hood_top - 5),
                                (arr_x, hood_top - 5), col, 2,
                                tipLength=0.4)

        # ── Brake lights on rear ──
        if self.ego_brake:
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (cx - 200, self.H - 12),
                          (cx + 200, self.H), (0, 0, 200), -1)
            cv2.addWeighted(overlay2, 0.35, frame, 0.65, 0, frame)

    def _draw_weather_effects(self, frame):
        if self.weather == "rain":
            for x, y, length, speed in self.rain_drops:
                if 0 <= x < self.W and 0 <= y < self.H:
                    end_y = min(self.H - 1, int(y + length))
                    end_x = max(0, int(x - length * 0.3))
                    cv2.line(frame, (x, y), (end_x, end_y),
                             (180, 180, 200), 1)
            overlay = frame.copy()
            for y in range(self.vp_y + 30, self.H, 3):
                left, right = self._get_road_edges_at_y(y)
                if (y + self.frame_count) % 6 < 2:
                    cv2.line(overlay, (left, y), (right, y),
                             (90, 90, 100), 1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        elif self.weather == "fog":
            fog_overlay = np.full_like(frame, (180, 180, 180))
            y_vals = np.arange(self.H, dtype=np.float32).reshape(-1, 1)
            dist_factors = np.maximum(
                0.0, 1.0 - (y_vals - self.vp_y) / max(1, self.H - self.vp_y))
            mask = 0.1 + 0.5 * dist_factors
            mask_3c = np.stack([mask] * 3, axis=2)
            frame[:] = (frame.astype(np.float32) * (1 - mask_3c) +
                        fog_overlay.astype(np.float32) * mask_3c
                        ).astype(np.uint8)

        elif self.weather == "night":
            dark = (frame.astype(np.float32) * 0.35).astype(np.uint8)
            cone_mask = np.zeros((self.H, self.W), dtype=np.float32)
            cone_pts = np.array([
                [self.W // 2 - 30, self.H - 60],
                [self.W // 2 - 250, self.vp_y + 50],
                [self.W // 2 + 250, self.vp_y + 50],
                [self.W // 2 + 30, self.H - 60],
            ], np.int32)
            cv2.fillPoly(cone_mask, [cone_pts], 1.0)
            cone_mask = cv2.GaussianBlur(cone_mask, (51, 51), 30)
            c3 = np.stack([cone_mask] * 3, axis=2)
            frame[:] = (dark.astype(np.float32) * (1 - c3 * 0.6) +
                        frame.astype(np.float32) * c3 * 0.6 +
                        dark.astype(np.float32) * (1 - c3) * 0.4
                        ).clip(0, 255).astype(np.uint8)

    # ── Dashboard & instruments ──
    def _draw_dashboard(self, frame):
        dash_x, dash_y = 10, self.H - 190
        dash_w, dash_h = 260, 145

        overlay = frame.copy()
        cv2.rectangle(overlay, (dash_x, dash_y),
                      (dash_x + dash_w, dash_y + dash_h), (20, 20, 20), -1)
        cv2.rectangle(overlay, (dash_x, dash_y),
                      (dash_x + dash_w, dash_y + dash_h), (60, 60, 60), 2)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        self._draw_gauge(frame, cx=dash_x + 70, cy=dash_y + 70,
                         radius=55, value=self.ego_speed, max_val=200,
                         label="km/h", colour=COL_CYAN,
                         ticks=[0, 40, 80, 120, 160, 200],
                         danger_zone=160)

        self._draw_gauge(frame, cx=dash_x + 195, cy=dash_y + 70,
                         radius=45, value=self.rpm / 1000, max_val=8,
                         label="x1000", colour=COL_GREEN,
                         ticks=[0, 2, 4, 6, 8],
                         danger_zone=6.5)

        # Fuel bar
        fx = dash_x + 15
        fy = dash_y + dash_h - 20
        fw = dash_w - 30
        fh = 10
        cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (60, 60, 60), -1)
        fill = int(fw * self.fuel)
        fc = COL_GREEN if self.fuel > 0.25 else COL_RED
        cv2.rectangle(frame, (fx, fy), (fx + fill, fy + fh), fc, -1)
        cv2.putText(frame, "FUEL", (fx, fy - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, COL_WHITE, 1)
        cv2.putText(frame, "E", (fx - 2, fy + fh + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, COL_WHITE, 1)
        cv2.putText(frame, "F", (fx + fw - 5, fy + fh + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, COL_WHITE, 1)

        # Gear
        cv2.putText(frame, f"D{self.gear}",
                    (dash_x + 125, dash_y + 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_GREEN, 2)

    def _draw_gauge(self, frame, cx, cy, radius, value, max_val,
                    label, colour, ticks, danger_zone):
        cv2.circle(frame, (cx, cy), radius, (40, 40, 40), -1)
        cv2.circle(frame, (cx, cy), radius, (80, 80, 80), 2)

        start_angle = 225
        end_angle = -45
        sweep = start_angle - end_angle

        for tick_val in ticks:
            frac = tick_val / max_val
            angle_deg = start_angle - frac * sweep
            angle_rad = math.radians(angle_deg)

            inner_r = radius - 10
            outer_r = radius - 3
            xi = int(cx + inner_r * math.cos(angle_rad))
            yi = int(cy - inner_r * math.sin(angle_rad))
            xo = int(cx + outer_r * math.cos(angle_rad))
            yo = int(cy - outer_r * math.sin(angle_rad))

            tc = COL_RED if tick_val >= danger_zone else COL_WHITE
            cv2.line(frame, (xi, yi), (xo, yo), tc, 2)

            lr = radius - 18
            lx = int(cx + lr * math.cos(angle_rad))
            ly = int(cy - lr * math.sin(angle_rad))
            cv2.putText(frame, str(int(tick_val)), (lx - 6, ly + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, COL_WHITE, 1)

        dz_frac = danger_zone / max_val
        dz_angle = start_angle - dz_frac * sweep
        cv2.ellipse(frame, (cx, cy), (radius - 5, radius - 5),
                    0, -dz_angle, -(start_angle - sweep), COL_RED, 3)

        val_frac = min(value / max_val, 1.0)
        n_deg = start_angle - val_frac * sweep
        n_rad = math.radians(n_deg)
        nl = radius - 12
        nx = int(cx + nl * math.cos(n_rad))
        ny = int(cy - nl * math.sin(n_rad))

        ncol = COL_RED if value >= danger_zone else colour
        cv2.line(frame, (cx, cy), (nx, ny), ncol, 2)
        cv2.circle(frame, (cx, cy), 4, COL_WHITE, -1)

        vs = f"{value:.0f}"
        (tw, th), _ = cv2.getTextSize(vs, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(frame, vs, (cx - tw // 2, cy + radius - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1)

        (tw2, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.25, 1)
        cv2.putText(frame, label, (cx - tw2 // 2, cy + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (150, 150, 150), 1)

    def _draw_minimap(self, frame):
        mm_w, mm_h = 140, 180
        mm_x = self.W - mm_w - 12
        mm_y = self.H - mm_h - 50

        overlay = frame.copy()
        cv2.rectangle(overlay, (mm_x, mm_y),
                      (mm_x + mm_w, mm_y + mm_h), (20, 30, 20), -1)
        cv2.rectangle(overlay, (mm_x, mm_y),
                      (mm_x + mm_w, mm_y + mm_h), (80, 100, 80), 2)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        cv2.putText(frame, "MAP", (mm_x + 5, mm_y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL_GREEN, 1)

        road_w_mm = mm_w * 0.5
        road_left_mm = mm_x + (mm_w - road_w_mm) / 2
        cv2.rectangle(frame, (int(road_left_mm), mm_y + 20),
                      (int(road_left_mm + road_w_mm), mm_y + mm_h - 5),
                      (60, 60, 60), -1)

        for li in range(1, self.num_lanes):
            lx = int(road_left_mm + road_w_mm * li / self.num_lanes)
            for dy in range(20, mm_h - 5, 8):
                cv2.line(frame, (lx, mm_y + dy), (lx, mm_y + dy + 4),
                         COL_YELLOW, 1)

        ego_mm_x = int(road_left_mm + road_w_mm / 2
                        + self.ego_x * road_w_mm / self.num_lanes)
        ego_mm_y = mm_y + mm_h - 20
        cv2.rectangle(frame, (ego_mm_x - 3, ego_mm_y - 5),
                      (ego_mm_x + 3, ego_mm_y + 5), COL_CYAN, -1)

        for v in self.vehicles:
            if v["dist_m"] < 0 or v["dist_m"] > 350:
                continue
            vmx = int(road_left_mm + road_w_mm / 2
                       + v["lane_offset"] * road_w_mm / self.num_lanes)
            vmy = int(ego_mm_y - v["dist_m"] / 350 * (mm_h - 40))
            if mm_y + 20 < vmy < mm_y + mm_h - 5:
                dc = COL_RED if v["braking"] else COL_WHITE
                cv2.rectangle(frame, (vmx - 2, vmy - 3),
                              (vmx + 2, vmy + 3), dc, -1)

        for p in self.pedestrians:
            if p["dist_m"] < 0 or p["dist_m"] > 350:
                continue
            pmx = int(road_left_mm + road_w_mm / 2
                       + p["lane_offset"] * road_w_mm / self.num_lanes)
            pmy = int(ego_mm_y - p["dist_m"] / 350 * (mm_h - 40))
            if mm_y + 20 < pmy < mm_y + mm_h - 5:
                cv2.circle(frame, (pmx, pmy), 2, COL_ORANGE, -1)

        for dist_label, dist_val in [("50m", 50), ("150m", 150), ("300m", 300)]:
            ly = int(ego_mm_y - dist_val / 350 * (mm_h - 40))
            if mm_y + 20 < ly < mm_y + mm_h - 10:
                cv2.line(frame, (mm_x + 5, ly), (mm_x + mm_w - 5, ly),
                         (50, 70, 50), 1)
                cv2.putText(frame, dist_label, (mm_x + 5, ly - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.22,
                            (100, 150, 100), 1)

    def _draw_rear_mirror(self, frame):
        mr_w, mr_h = 200, 80
        mr_x = self.W // 2 - mr_w // 2
        mr_y = 55

        overlay = frame.copy()
        cv2.rectangle(overlay, (mr_x, mr_y),
                      (mr_x + mr_w, mr_y + mr_h), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (mr_x, mr_y),
                      (mr_x + mr_w, mr_y + mr_h), (80, 80, 80), 2)

        cv2.putText(frame, "REAR VIEW",
                    (mr_x + mr_w // 2 - 40, mr_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)

        # Sky portion of mirror (safe rectangle fill)
        sky_y1 = max(mr_y + 15, 0)
        sky_y2 = max(mr_y + mr_h // 2, sky_y1)
        x1 = max(mr_x + 2, 0)
        x2 = min(mr_x + mr_w - 2, self.W)
        if sky_y2 > sky_y1 and x2 > x1:
            cv2.rectangle(frame, (x1, sky_y1), (x2, sky_y2), (90, 70, 55), -1)
        # Road portion of mirror
        road_y2 = min(mr_y + mr_h - 2, self.H)
        if road_y2 > sky_y2 and x2 > x1:
            cv2.rectangle(frame, (x1, sky_y2), (x2, road_y2), (55, 55, 55), -1)

        for bv in self.behind_vehicles:
            dist_frac = bv["dist_m"] / 150.0
            if dist_frac > 1 or dist_frac < 0.05:
                continue
            bv_y = int(mr_y + mr_h // 2
                       + (1 - dist_frac) * (mr_h // 2 - 5))
            sm = max(0.2, 1.0 - dist_frac * 0.8)
            bw = max(3, int(15 * sm))
            bh = max(2, int(10 * sm))

            lane_frac = ((bv["lane"] - (self.num_lanes - 1) / 2.0)
                         / (self.num_lanes / 2.0))
            bvx = int(mr_x + mr_w // 2 - lane_frac * mr_w * 0.3)

            cv2.rectangle(frame, (bvx - bw // 2, bv_y - bh),
                          (bvx + bw // 2, bv_y), bv["colour"], -1)
            hs = max(1, int(2 * sm))
            cv2.circle(frame, (bvx - bw // 3, bv_y - 1), hs,
                       (200, 255, 255), -1)
            cv2.circle(frame, (bvx + bw // 3, bv_y - 1), hs,
                       (200, 255, 255), -1)

    def _draw_turn_signals(self, frame):
        flash_on = (self.frame_count // 10) % 2 == 0

        if self.ego_turn_left and flash_on:
            pts = np.array([
                [30, self.H // 2],
                [60, self.H // 2 - 25],
                [60, self.H // 2 - 10],
                [90, self.H // 2 - 10],
                [90, self.H // 2 + 10],
                [60, self.H // 2 + 10],
                [60, self.H // 2 + 25],
            ], np.int32)
            cv2.fillPoly(frame, [pts], COL_ORANGE)
            cv2.putText(frame, "LEFT", (35, self.H // 2 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_ORANGE, 2)

        if self.ego_turn_right and flash_on:
            pts = np.array([
                [self.W - 30, self.H // 2],
                [self.W - 60, self.H // 2 - 25],
                [self.W - 60, self.H // 2 - 10],
                [self.W - 90, self.H // 2 - 10],
                [self.W - 90, self.H // 2 + 10],
                [self.W - 60, self.H // 2 + 10],
                [self.W - 60, self.H // 2 + 25],
            ], np.int32)
            cv2.fillPoly(frame, [pts], COL_ORANGE)
            cv2.putText(frame, "RIGHT", (self.W - 80, self.H // 2 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_ORANGE, 2)

    def _draw_telemetry(self, frame):
        tx = self.W - 220
        ty = 55

        overlay = frame.copy()
        cv2.rectangle(overlay, (tx, ty), (tx + 210, ty + 80),
                      (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (tx, ty), (tx + 210, ty + 80),
                      (60, 60, 60), 1)

        lines = [
            f"ODO: {self.odometer / 1000:.2f} km",
            f"Signal: {self.signal_state.upper()} ({self.signal_pos_m:.0f}m)",
            f"Close calls: {self.close_call_count}",
            f"Weather: {self.weather.title()}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (tx + 8, ty + 16 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, COL_WHITE, 1)

    # ── ADAS analysis ──
    def _adas_analyse(self, frame):
        cfg = self.cfg
        warnings = []
        active_alerts = []
        closest_dist = 999.0

        for v in self.vehicles:
            if v["dist_m"] < 3:
                continue
            lane_diff = abs(v["lane_offset"] - self.ego_x * 0.5)
            if lane_diff > 1.2:
                continue

            est_dist = v["dist_m"] * 0.25
            if est_dist < closest_dist:
                closest_dist = est_dist

            sx, sy, scale = self._world_to_screen(
                v["lane_offset"], v["dist_m"])
            scr_t = max(0.01, (sy - self.vp_y) / max(1, self.H - self.vp_y))
            _lane_w = self.road_width_bottom * scr_t / self.num_lanes
            vw = max(8, int(_lane_w * 0.55))
            vh = max(10, int(vw * 0.85)) if v.get("type") == "car" else max(12, int(vw * 1.3))
            box = [sx - vw // 2, sy - vh, sx + vw // 2, sy]

            severity = "safe"
            if est_dist < cfg["fcw_danger_dist"]:
                severity = "danger"
            elif est_dist < cfg["fcw_warning_dist"]:
                severity = "warning"

            self.hud.draw_vehicle_info(
                frame, box, est_dist,
                abs(self.ego_speed - v["speed"]), severity)

        if closest_dist < cfg["fcw_danger_dist"]:
            warnings.append("FCW")
            active_alerts.append(("BRAKE! COLLISION RISK", COL_RED))
            if self.frame_count % 30 == 0:
                self.close_call_count += 1
        elif closest_dist < cfg["fcw_warning_dist"]:
            warnings.append("FCW")

        ego_lane_center = self.ego_lane - (self.num_lanes - 1) / 2.0
        lane_drift = self.ego_x - ego_lane_center
        if abs(lane_drift) > 0.38:
            dep_dir = "LEFT" if lane_drift < 0 else "RIGHT"
            warnings.append("LDW")
            if not active_alerts:
                active_alerts.append(
                    (f"LANE DEPARTURE - {dep_dir}", COL_ORANGE))

        for p in self.pedestrians:
            if p["dist_m"] < 5 or p["dist_m"] > 150:
                continue
            lane_dist = abs(p["lane_offset"] - self.ego_x * 0.5)
            if lane_dist < 1.5 and p["dist_m"] < 80:
                warnings.append("PED")
                flash_on = (self.frame_count // 6) % 2 == 0
                if flash_on:
                    sx, sy, scale = self._world_to_screen(
                        p["lane_offset"], p["dist_m"])
                    pw = max(4, int(20 * scale))
                    ph = max(8, int(50 * scale))
                    box = [sx - pw // 2, sy - ph, sx + pw // 2, sy]
                    self.hud.draw_pedestrian_danger(frame, box, True)
                if not any(a[0].startswith("BRAKE") for a in active_alerts):
                    active_alerts.insert(
                        0, ("!! PEDESTRIAN AHEAD !!", COL_RED))
                break

        if (self.signal_state == "red" and self.signal_pos_m < 50
                and self.ego_speed > 20):
            if "FCW" not in warnings:
                warnings.append("FCW")
            if not any("RED" in a[0] for a in active_alerts):
                active_alerts.append(("RED LIGHT - BRAKE!", COL_RED))

        return warnings, active_alerts, closest_dist

    @staticmethod
    def _lerp_colour(c1, c2, t):
        return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


# ============================================================================
#  Mode Runner
# ============================================================================
def show_menu():
    print()
    print("=" * 65)
    print("     Advanced ADAS - Pedestrian & Vehicle Safety System")
    print("=" * 65)
    print()
    print("  Select a mode:")
    print()
    print("    [1]  Upload & Process Video")
    print("         Analyse a video file with full ADAS overlay")
    print("         (FCW, LDW, Lane Detection, Distance, Speed)")
    print()
    print("    [2]  Real-Time Webcam")
    print("         Live ADAS from your camera feed")
    print()
    print("    [3]  Traffic Simulation (Advanced)")
    print("         Perspective 3D road, day/night cycle, weather,")
    print("         dashboard gauges, mini-map, traffic signals,")
    print("         rear-view mirror, and full ADAS warnings")
    print()
    print("    [Q]  Quit")
    print()
    print("-" * 65)


def get_video_path():
    print()
    while True:
        path = input("  Enter video file path (or 'back' to return): ").strip()
        if path.lower() == 'back':
            return None
        path = path.strip('"').strip("'")
        if Path(path).is_file():
            return path
        print(f"  [ERROR] File not found: {path}")
        print("  Please enter a valid path.")


def run_interactive(cfg: dict):
    while True:
        show_menu()
        choice = input("  Your choice [1/2/3/Q]: ").strip().lower()

        if choice == '1':
            video_path = get_video_path()
            if video_path is None:
                continue
            run_cfg = {**cfg, "video_path": video_path}
            out_name = Path(video_path).stem + "_adas_output.mp4"
            run_cfg["output_path"] = out_name
            print(f"\n  Processing: {video_path}")
            print(f"  Output:     {out_name}")
            print(f"  Press 'Q' in the video window to stop early.\n")
            adas = AdvancedADAS(run_cfg)
            adas.run()
            print(f"\n  Done! Output saved to: {out_name}")

        elif choice == '2':
            run_cfg = {**cfg, "video_path": None,
                       "output_path": "output_realtime.mp4"}
            print("\n  Starting real-time webcam ADAS...")
            print("  Press 'Q' in the window to stop.\n")
            adas = AdvancedADAS(run_cfg)
            adas.run()

        elif choice == '3':
            print("\n  Loading advanced simulation...")
            sim = TrafficSimulation(cfg, None)
            sim.run()

        elif choice in ('q', 'quit', 'exit'):
            print("\n  Goodbye!\n")
            break

        else:
            print("  Invalid choice. Please enter 1, 2, 3, or Q.")


# ============================================================================
#  CLI
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Advanced ADAS - Pedestrian & Vehicle Safety System")
    p.add_argument("--mode", choices=["menu", "video", "webcam", "sim"],
                   default="menu",
                   help="Run mode: menu (interactive), video, webcam, or sim")
    p.add_argument("--model", default=DEFAULT_CONFIG["model_path"],
                   help="Path to YOLO .pt model")
    p.add_argument("--video", default=None,
                   help="Input video path (for video mode)")
    p.add_argument("--output", default=DEFAULT_CONFIG["output_path"],
                   help="Output video path")
    p.add_argument("--conf", type=float,
                   default=DEFAULT_CONFIG["conf_threshold"],
                   help="Detection confidence threshold")
    p.add_argument("--fcw-danger", type=float,
                   default=DEFAULT_CONFIG["fcw_danger_dist"],
                   help="FCW danger distance (metres)")
    p.add_argument("--fcw-warning", type=float,
                   default=DEFAULT_CONFIG["fcw_warning_dist"],
                   help="FCW warning distance (metres)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = {
        **DEFAULT_CONFIG,
        "model_path": args.model,
        "video_path": args.video,
        "output_path": args.output,
        "conf_threshold": args.conf,
        "fcw_danger_dist": args.fcw_danger,
        "fcw_warning_dist": args.fcw_warning,
    }

    if args.mode == "menu":
        run_interactive(cfg)
    elif args.mode == "video":
        if not args.video:
            print("[ERROR] --video path required for video mode")
            sys.exit(1)
        adas = AdvancedADAS(cfg)
        adas.run()
    elif args.mode == "webcam":
        cfg["video_path"] = None
        adas = AdvancedADAS(cfg)
        adas.run()
    elif args.mode == "sim":
        sim = TrafficSimulation(cfg, None)
        sim.run()
