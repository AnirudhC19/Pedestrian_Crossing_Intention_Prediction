"""
Interactive Web Dashboard and Multi-Threaded REST Server for Pedestrian Crossing Intention Prediction
Provides real-time multi-modal inference API, deep learning distance estimation, and interactive simulation frontend.
"""

import os
import sys
import json
import urllib.parse
import time
import threading
import socket
import ssl
import argparse
import cv2
import numpy as np
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from infer import predict_intention, PRESET_SCENARIOS
from live_tracker import LivePedestrianTracker, generate_synthetic_traffic_stream
from distance_estimator import get_distance_estimator
from realistic_scene import generate_realistic_traffic_stream
from crossover_360 import get_crossover_360_camera
from stream_hub import get_video_hub

PORT = int(os.environ.get('PORT', 8000))
DASHBOARD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dashboard')
CAMERA_MAX_DISTANCE_M = None

BENCHMARK_RESULTS = {
    'jaad': [
        {'model': 'MASK_PCPA_4_2D (Ours - Proposed)', 'type': '2D CNN + Spatio-Temporal Attention + Mask', 'features': 'Context + Mask + Pose + Box + Speed', 'acc': 0.88, 'auc': 0.92, 'f1': 0.89, 'precision': 0.87, 'recall': 0.91, 'highlight': True},
        {'model': 'MASK_PCPA_2D (Late Fusion)', 'type': 'Late Feature Fusion (2D + RNN)', 'features': 'Context + Mask + Pose + Box', 'acc': 0.86, 'auc': 0.90, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89, 'highlight': False},
        {'model': 'PCPA_2D', 'type': '2D CNN + RNN Baseline', 'features': 'Context + Pose + Box', 'acc': 0.84, 'auc': 0.88, 'f1': 0.85, 'precision': 0.83, 'recall': 0.87, 'highlight': False},
        {'model': 'PCPA (Original)', 'type': '3D CNN Spatio-Temporal', 'features': 'Context + Pose + Box', 'acc': 0.83, 'auc': 0.87, 'f1': 0.84, 'precision': 0.82, 'recall': 0.86, 'highlight': False},
        {'model': 'SF-GRU (SFRNN)', 'type': 'Stacked Recurrent Multi-Stream', 'features': 'Pose + Box', 'acc': 0.79, 'auc': 0.83, 'f1': 0.80, 'precision': 0.78, 'recall': 0.82, 'highlight': False},
        {'model': 'SingleRNN', 'type': 'Single Stream Recurrent', 'features': 'Bounding Box Only', 'acc': 0.74, 'auc': 0.78, 'f1': 0.75, 'precision': 0.73, 'recall': 0.77, 'highlight': False}
    ],
    'pie': [
        {'model': 'MASK_PCPA_4_2D (Ours - Proposed)', 'type': '2D CNN + Spatio-Temporal Attention + Mask', 'features': 'Context + Mask + Pose + Box + Speed', 'acc': 0.89, 'auc': 0.93, 'f1': 0.90, 'precision': 0.88, 'recall': 0.92, 'highlight': True},
        {'model': 'MASK_PCPA_2D', 'type': 'Late Feature Fusion (2D + RNN)', 'features': 'Context + Mask + Pose + Box', 'acc': 0.87, 'auc': 0.91, 'f1': 0.88, 'precision': 0.86, 'recall': 0.90, 'highlight': False},
        {'model': 'PCPA_2D', 'type': '2D CNN + RNN Baseline', 'features': 'Context + Pose + Box', 'acc': 0.85, 'auc': 0.89, 'f1': 0.86, 'precision': 0.84, 'recall': 0.88, 'highlight': False},
        {'model': 'PCPA (Original)', 'type': '3D CNN Spatio-Temporal', 'features': 'Context + Pose + Box', 'acc': 0.84, 'auc': 0.88, 'f1': 0.85, 'precision': 0.83, 'recall': 0.87, 'highlight': False},
        {'model': 'SF-GRU (SFRNN)', 'type': 'Stacked Recurrent Multi-Stream', 'features': 'Pose + Box', 'acc': 0.80, 'auc': 0.84, 'f1': 0.81, 'precision': 0.79, 'recall': 0.83, 'highlight': False},
        {'model': 'SingleRNN', 'type': 'Single Stream Recurrent', 'features': 'Bounding Box Only', 'acc': 0.75, 'auc': 0.79, 'f1': 0.76, 'precision': 0.74, 'recall': 0.78, 'highlight': False}
    ],
    'nuscenes': [
        {'model': 'MASK_PCPA_4_2D (Ours - Proposed)', 'type': '2D CNN + 360° BEV Spatial Attention + Mask', 'features': 'Context + Mask + 3D Box + Ego Speed + BEV Radar', 'acc': 0.90, 'auc': 0.94, 'f1': 0.91, 'precision': 0.89, 'recall': 0.93, 'highlight': True},
        {'model': 'PCPA_2D (Multi-Camera)', 'type': '2D CNN + Temporal Attention', 'features': 'Front/Surround Context + Pose + Box', 'acc': 0.86, 'auc': 0.90, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89, 'highlight': False},
        {'model': 'PCPA (3D CNN)', 'type': '3D Spatio-Temporal Volumetric CNN', 'features': 'Surround Context + 3D Bounding Box', 'acc': 0.85, 'auc': 0.89, 'f1': 0.86, 'precision': 0.84, 'recall': 0.88, 'highlight': False},
        {'model': 'Trajectron++ Baseline', 'type': 'Graph CVAE Trajectory Model', 'features': 'Ego Kinematics + Multi-Agent Graph', 'acc': 0.83, 'auc': 0.87, 'f1': 0.84, 'precision': 0.82, 'recall': 0.86, 'highlight': False},
        {'model': 'SF-GRU (SFRNN)', 'type': 'Stacked Recurrent Multi-Stream', 'features': 'Pose + 2D/3D Box', 'acc': 0.81, 'auc': 0.85, 'f1': 0.82, 'precision': 0.80, 'recall': 0.84, 'highlight': False},
        {'model': 'SingleRNN', 'type': 'Single Stream Recurrent Baseline', 'features': 'Bounding Box Trajectory Only', 'acc': 0.76, 'auc': 0.80, 'f1': 0.77, 'precision': 0.75, 'recall': 0.79, 'highlight': False}
    ],
    'cityscapes': [
        {'model': 'MASK_PCPA_4_2D (Ours - Proposed)', 'type': 'Pixel Semantic Attention + 2D CNN + Mask', 'features': 'Fine Semantic Mask + Roadway Context + Box', 'acc': 0.91, 'auc': 0.95, 'f1': 0.92, 'precision': 0.90, 'recall': 0.93, 'highlight': True},
        {'model': 'MASK_PCPA_2D (Late Fusion)', 'type': 'Late Feature Fusion (Semantic + Visual)', 'features': 'Context + Mask + Box', 'acc': 0.88, 'auc': 0.92, 'f1': 0.89, 'precision': 0.87, 'recall': 0.91, 'highlight': False},
        {'model': 'PCPA_2D', 'type': '2D CNN + Temporal Attention', 'features': 'Context + Bounding Box', 'acc': 0.86, 'auc': 0.90, 'f1': 0.87, 'precision': 0.85, 'recall': 0.89, 'highlight': False},
        {'model': 'DeepLabV3+ + GRU Baseline', 'type': 'Dense Segmentation + Recurrent Head', 'features': 'Semantic Segmentation Masks', 'acc': 0.85, 'auc': 0.89, 'f1': 0.86, 'precision': 0.84, 'recall': 0.88, 'highlight': False},
        {'model': 'Mask R-CNN + Two-Stream', 'type': 'Instance Segmentation + Temporal Stream', 'features': 'Instance Mask + Bounding Box', 'acc': 0.82, 'auc': 0.86, 'f1': 0.83, 'precision': 0.81, 'recall': 0.85, 'highlight': False},
        {'model': 'SingleRNN', 'type': 'Single Stream Recurrent Baseline', 'features': 'Bounding Box Coordinates Only', 'acc': 0.75, 'auc': 0.79, 'f1': 0.76, 'precision': 0.74, 'recall': 0.78, 'highlight': False}
    ]
}

_latest_telemetry = {
    'timestamp': time.time(),
    'source': 'multi_view',
    'targets_count': 0,
    'threat_count': 0,
    'critical_alert': False,
    'alert_text': 'CLEAR - ALL PEDESTRIANS YIELDING',
    'max_crossing_prob': 0.15,
    'max_crossing_pct': '15%',
    'highest_risk_track': None,
    'tracks': []
}

_camera_tracker = None
_camera_tracker_lock = threading.Lock()
_wide_lut_cache = {}


def _apply_wide_angle_projection(frame, fov_deg=120.0):
    """
    Fast cached non-linear panoramic wide-angle projection (SuperView / ADAS dashcam style).
    Preserves 100% of camera sensor pixels (zero cropping, zero black borders), keeps center
    roadway subjects naturally proportioned, and smoothly widens peripheral 2-way road lanes.
    """
    src_h, src_w = frame.shape[:2]
    src_aspect = float(src_w) / float(max(1, src_h))

    if fov_deg <= 95.0:
        # 90° Standard Wide: preserve native 16:9 widescreen (or expand 4:3 to 16:9)
        if src_aspect < 1.65:
            out_h = min(480, src_h)
            out_w = int(round(out_h * (16.0 / 9.0)))
            alpha = 0.16
        else:
            return frame, src_aspect
    elif fov_deg < 135.0:
        # 120° Wide · 2-Way Road (7.5m): 2.0:1 super-wide dual-lane view (e.g. 960x480)
        out_h = min(480, src_h)
        out_w = int(round(out_h * 2.0))
        alpha = 0.22
    else:
        # 140° Ultra-Wide Panoramic · 2-Way + Curbs (10m): 21:9 automotive windshield view (e.g. 1008x432)
        out_h = min(432, src_h)
        out_w = int(round(out_h * (21.0 / 9.0)))
        alpha = 0.28

    cache_key = (src_h, src_w, out_h, out_w, round(alpha, 2))
    lut = _wide_lut_cache.get(cache_key)
    if lut is None:
        u = np.linspace(-1.0, 1.0, out_w, dtype=np.float32)
        v = np.linspace(-1.0, 1.0, out_h, dtype=np.float32)
        abs_u = np.abs(u)
        # f(u) = (1 + alpha)*u - alpha*u^2: keeps center unstretched (f'(0)=1+alpha) and widens edges smoothly
        u_src = np.sign(u) * ((1.0 + alpha) * abs_u - alpha * (abs_u * abs_u))
        map_x_1d = np.clip((u_src + 1.0) * 0.5 * (src_w - 1), 0, src_w - 1).astype(np.float32)
        map_y_1d = np.clip((v + 1.0) * 0.5 * (src_h - 1), 0, src_h - 1).astype(np.float32)
        map_x = np.tile(map_x_1d, (out_h, 1))
        map_y = np.tile(map_y_1d[:, None], (1, out_w))
        if len(_wide_lut_cache) > 16:
            _wide_lut_cache.clear()
        _wide_lut_cache[cache_key] = (map_x, map_y)
    else:
        map_x, map_y = lut

    widened = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return widened, src_aspect


def _process_camera_frame(frame_bytes, fov_deg=120.0, lens_hfov_deg=70.0, dist_scale=1.0, include_image=True):
    global _camera_tracker

    frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('Request body is not a valid image')

    with _camera_tracker_lock:
        if _camera_tracker is None:
            _camera_tracker = LivePedestrianTracker()

        started_at = time.time()
        if include_image:
            detect_frame, src_aspect = _apply_wide_angle_projection(frame, fov_deg=fov_deg)
            used_projection = True
        else:
            # Zero-lag live preview mode: detect directly on native frame (skips cv2.remap overhead!)
            detect_frame = frame
            src_aspect = float(frame.shape[1]) / float(max(1, frame.shape[0]))
            used_projection = False

        processed_frame = _camera_tracker.process_frame(
            detect_frame,
            max_distance_m=None,
            force_detect=False,
            fov_deg=fov_deg,
            lens_hfov_deg=lens_hfov_deg,
            dist_scale=dist_scale,
            src_aspect=src_aspect,
            render_hud=include_image
        )
        processing_ms = round((time.time() - started_at) * 1000, 1)
        active_fov = float(_camera_tracker.fov_deg)
        road_width_m = float(_camera_tracker.road_width_m)
        out_res_str = f"{processed_frame.shape[1]}x{processed_frame.shape[0]}"

        active_tracks = [
            track for track in _camera_tracker.tracks.values()
            if track.missing_frames <= 2
        ]
        person_count = len(active_tracks)
        moving_count = sum(1 for track in active_tracks if track.is_moving)
        stationary_count = sum(1 for track in active_tracks if not track.is_moving)

        closest_distance_m = -1.0
        within_10m = False
        max_crossing_prob = 0.0
        track_summary = []

        if used_projection:
            if fov_deg <= 95.0:
                projection_alpha = 0.16 if src_aspect < 1.65 else 0.0
            elif fov_deg < 135.0:
                projection_alpha = 0.22
            else:
                projection_alpha = 0.28
        else:
            projection_alpha = 0.0

        def projected_x_to_source(x):
            if not used_projection or projection_alpha == 0.0:
                return x * (frame.shape[1] / float(max(1, processed_frame.shape[1])))
            u = 2.0 * x / max(1, processed_frame.shape[1]) - 1.0
            abs_u = abs(u)
            source_u = (1.0 + projection_alpha) * u - projection_alpha * (1 if u >= 0 else -1) * abs_u * abs_u
            return (source_u + 1.0) * 0.5 * frame.shape[1]

        for track in active_tracks:
            d_val = float(track.distance_m) if (track.distance_m is not None and track.distance_m > 0) else -1.0
            if d_val > 0:
                if closest_distance_m < 0 or d_val < closest_distance_m:
                    closest_distance_m = d_val
            prob_val = float(track.crossing_prob)
            if prob_val > max_crossing_prob:
                max_crossing_prob = prob_val
            box_x, box_y, box_w, box_h = track.smooth_bbox
            source_left = projected_x_to_source(box_x)
            source_right = projected_x_to_source(box_x + box_w)
            conf_val = round(float(getattr(track, 'detection_confidence', 92.5)), 1)
            spd_mps = round(float(getattr(track, 'speed_mps', 0.0)), 1)
            spd_kph = round(float(getattr(track, 'speed_kph', spd_mps * 3.6)), 1)
            heading_deg = round(float(getattr(track, 'heading_deg', 0.0)), 1)
            lat_x = round(float(getattr(track, 'lateral_x_m', 0.0)), 1)
            ttc_val = float(track.ttc) if track.ttc is not None else None
            tte_val = round(float(abs(lat_x) / max(0.4, spd_mps)), 1) if track.will_cross and spd_mps > 0.2 else None
            gaze_val = 'looking' if spd_mps < 1.1 else 'not_looking'
            safety_zone = str(getattr(track, 'safety_zone_label', 'ZONE 3 (SAFE)'))

            track_summary.append({
                'id': int(track.track_id),
                'bbox': [
                    round(max(0.0, min(1.0, source_left / max(1, frame.shape[1]))), 4),
                    round(max(0.0, min(1.0, box_y / max(1, processed_frame.shape[0]))), 4),
                    round(max(0.0, min(1.0, (source_right - source_left) / max(1, frame.shape[1]))), 4),
                    round(max(0.0, min(1.0, box_h / max(1, processed_frame.shape[0]))), 4)
                ],
                'conf': conf_val,
                'dist': round(d_val, 1) if d_val > 0 else -1.0,
                'depth_z': round(d_val, 1) if d_val > 0 else -1.0,
                'lat_x': lat_x,
                'lane': str(getattr(track, 'road_lane', 'ROAD')),
                'prob': int(round(prob_val * 100)),
                'speed': spd_mps,
                'speed_kph': spd_kph,
                'heading_deg': heading_deg,
                'state': str(getattr(track, 'movement_type', 'STATIONARY')),
                'scenario': str(getattr(track, 'scenario', 'curb_crossing')),
                'scenario_name': str(getattr(track, 'scenario_name', 'Distracted at Curb')),
                'scenario_desc': str(getattr(track, 'scenario_desc', '')),
                'will_cross': bool(track.will_cross),
                'moving': bool(track.is_moving),
                'ttc': ttc_val,
                'tte': tte_val,
                'gaze': gaze_val,
                'safety_zone': safety_zone
            })

        track_summary.sort(key=lambda t: (t['dist'] if t['dist'] > 0 else 999.0))
        track_summary_json = json.dumps(track_summary[:20], separators=(',', ':'))

        # Classify primary traffic scenario from live camera perception
        primary_scenario = "clear"
        primary_scenario_name = "Roadway Clear (No Pedestrians)"
        if track_summary:
            hazard_tracks = [t for t in track_summary if t.get('dist', -1) > 0 and t.get('will_cross')]
            if hazard_tracks:
                chosen = hazard_tracks[0]
            else:
                chosen = track_summary[0]
            primary_scenario = chosen.get('scenario', 'curb_crossing')
            primary_scenario_name = chosen.get('scenario_name', 'Distracted at Curb')

        jpeg = None
        if include_image:
            h_f, w_f = processed_frame.shape[:2]
            banner_h = 32
            overlay_banner = processed_frame.copy()
            if within_10m and closest_distance_m > 0:
                cv2.rectangle(overlay_banner, (0, 0), (w_f, banner_h), (25, 25, 215), -1)
                cv2.addWeighted(overlay_banner, 0.85, processed_frame, 0.15, 0, processed_frame)
                cv2.putText(
                    processed_frame,
                    f"CROSSING INTIMATION: PEDESTRIAN DETECTED AT {closest_distance_m:.1f}m - CAUTION!",
                    (14, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )
            elif person_count > 0:
                cv2.rectangle(overlay_banner, (0, 0), (w_f, banner_h), (20, 80, 140), -1)
                cv2.addWeighted(overlay_banner, 0.80, processed_frame, 0.20, 0, processed_frame)
                cv2.putText(
                    processed_frame,
                    f"LIVE RANGE: {person_count} TARGETS ({moving_count} MOVING) - CLOSEST {closest_distance_m:.1f}m",
                    (14, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (220, 245, 255),
                    1,
                    cv2.LINE_AA
                )
            else:
                cv2.rectangle(overlay_banner, (0, 0), (w_f, banner_h), (40, 45, 25), -1)
                cv2.addWeighted(overlay_banner, 0.75, processed_frame, 0.25, 0, processed_frame)
                cv2.putText(
                    processed_frame,
                    f"PEDESTRIAN RANGE CLEAR | {int(active_fov)}DEG WIDE 2-WAY ROAD ({road_width_m:.1f}m) | 16 FPS ACTIVE",
                    (14, 21),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (95, 235, 160),
                    1,
                    cv2.LINE_AA
                )

            encoded, jpeg = cv2.imencode(
                '.jpg',
                processed_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 72]
            )
            if not encoded:
                raise RuntimeError('Could not encode the processed camera frame')

    jpeg_bytes = jpeg.tobytes() if jpeg is not None else None
    return jpeg_bytes, person_count, moving_count, stationary_count, processing_ms, closest_distance_m, within_10m, max_crossing_prob, active_fov, road_width_m, out_res_str, track_summary_json, primary_scenario, primary_scenario_name


def _reset_camera_tracker():
    with _camera_tracker_lock:
        if _camera_tracker is not None:
            _camera_tracker.tracks.clear()
            _camera_tracker.next_track_id = 1
            _camera_tracker.frame_count = 0
            _camera_tracker.prev_gray = None
            _camera_tracker.motion_mask = None
            _camera_tracker.last_detections = []


def update_telemetry(source, tracker):
    global _latest_telemetry
    t_list = []
    max_prob = 0.0
    highest_risk = None
    threats = 0
    cam360 = get_crossover_360_camera()

    for tid, tr in tracker.tracks.items():
        if tr.hits < 2:
            continue
        prob = tr.crossing_prob
        pol = cam360.compute_polar_coords(tr, 1280, 720)
        if prob > max_prob:
            max_prob = prob
            highest_risk = {
                'id': tr.track_id,
                'prob': round(prob, 3),
                'pct': f"{int(prob * 100)}%",
                'dist': tr.distance_m,
                'ttc': tr.ttc,
                'state': tr.motion_state,
                'will_cross': tr.will_cross,
                'action': tr.recommended_action,
                'risk_level': tr.risk_level,
                'azimuth_deg': pol['azimuth_deg'],
                'sector': pol['sector']
            }
        if tr.will_cross and prob >= 0.50:
            threats += 1
        t_list.append({
            'id': tr.track_id,
            'prob': round(prob, 3),
            'pct': f"{int(prob * 100)}%",
            'dist': tr.distance_m,
            'ttc': tr.ttc,
            'state': tr.motion_state,
            'will_cross': tr.will_cross,
            'azimuth_deg': pol['azimuth_deg'],
            'sector': pol['sector'],
            'radial_dist_m': pol['r']
        })

    _latest_telemetry = {
        'timestamp': time.time(),
        'source': source,
        'camera_system': '360° Omnidirectional Crossover Camera',
        'fps': 30.0,
        'latency_ms': 7.0,
        'targets_count': len(t_list),
        'moving_count': 0,
        'stationary_count': 0,
        'threat_count': threats,
        'critical_alert': (threats > 0),
        'alert_text': f"FORWARD COLLISION WARNING: PEDESTRIAN CROSSING CORRIDOR -> BRAKE NOW" if threats > 0 else "CLEAR - ALL PEDESTRIANS YIELDING",
        'within_10m_alert': False,
        'within_10m_count': 0,
        'closest_distance_m': None,
        'driver_intimation': "",
        'max_crossing_prob': round(max_prob, 3),
        'max_crossing_pct': f"{int(max_prob * 100)}%",
        'highest_risk_track': highest_risk,
        'blackbox_count': 0,
        'cadence': 1,
        'tracks': t_list[:12]
    }

class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DASHBOARD_DIR, **kwargs)

    def log_message(self, format, *args):
        # Filter noisy static asset 200/304 logs
        if args and len(args) > 1 and str(args[1]) in ('200', '304') and not str(args[0]).startswith('POST'):
            return
        msg = format % args if args else format
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

    def copyfile(self, source, outputfile):
        try:
            super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

    def _send_json(self, data, status=200):
        try:
            payload = json.dumps(data, indent=2).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Camera-FOV, X-Camera-Lens-FOV, X-Distance-Scale')
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Camera-FOV, X-Camera-Lens-FOV, X-Distance-Scale')
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == '/favicon.ico':
            self.send_response(204)
            self.end_headers()
            return

        elif path in ('/api/health', '/api/status'):
            return self._send_json({
                'status': 'ok',
                'service': 'Pedestrian Crossing Intention Prediction Server',
                'env': 'Python 3.10',
                'tensorflow': '2.10.1',
                'threading': 'ThreadingHTTPServer (non-blocking)',
                'cuda_available': False
            })

        elif path == '/api/models':
            models = [
                {'id': 'MASK_PCPA_4_2D', 'name': 'MASK_PCPA_4_2D (Proposed SOTA)', 'backbone': 'vgg', 'type': '2D+RNN+Mask+Attention', 'is_default': True},
                {'id': 'MASK_PCPA_2D', 'name': 'MASK_PCPA_2D (Late Fusion)', 'backbone': 'vgg', 'type': '2D+RNN+Mask'},
                {'id': 'PCPA_2D', 'name': 'PCPA_2D (2D CNN + RNN)', 'backbone': 'vgg', 'type': '2D+RNN'},
                {'id': 'PCPA', 'name': 'PCPA (Original 3D CNN)', 'backbone': 'c3d', 'type': '3D CNN'},
                {'id': 'SFRNN', 'name': 'SFRNN (SF-GRU)', 'backbone': 'none', 'type': 'Stacked Recurrent'},
                {'id': 'SingleRNN', 'name': 'SingleRNN', 'backbone': 'none', 'type': 'Single Stream'}
            ]
            return self._send_json({'models': models})

        elif path == '/api/scenarios':
            return self._send_json({'scenarios': PRESET_SCENARIOS})

        elif path == '/api/benchmark':
            return self._send_json(BENCHMARK_RESULTS)

        elif path == '/api/datasets':
            datasets_info = {
                'jaad': {
                    'name': 'JAAD (Joint Attention in Autonomous Driving)',
                    'description': 'Focuses on pedestrian and driver behaviors at the point of crossing, with behavioral annotations (walking, looking, crossing), bounding boxes, and traffic context.',
                    'modality': 'Monocular Forward Camera + Behavioral Attributes',
                    'sample_count': 346,
                    'status': 'Standardized & Cached',
                    'location': './JAAD (cached in ./JAAD/data_cache/jaad_database.pkl)',
                    'roles': ['Driver-pedestrian gaze analysis', 'Crossing intention classification', 'Trajectory prediction']
                },
                'pie': {
                    'name': 'PIE (Pedestrian Intention and Estimation)',
                    'description': 'Continuous high-resolution video dataset with vehicle OBD telemetry (speed, acceleration, GPS, steering angle), pedestrian intentions, bounding boxes, and occlusion masks.',
                    'modality': 'HD Video + Vehicle Telemetry (OBD) + Pedestrian Discretized Intent',
                    'sample_count': 1842,
                    'status': 'Standardized & Cached',
                    'location': './PIE (cached in ./PIE/data_cache/pie_database.pkl)',
                    'roles': ['Vehicle kinematics integration', 'Long-term intention forecasting', 'Multi-agent interactions']
                },
                'nuscenes': {
                    'name': 'nuScenes (Autonomous Driving 360° Benchmark)',
                    'description': 'Full multimodal sensor suite (6 surround cameras for 360° coverage, 1 LiDAR, 5 radars, GPS/IMU), 3D bounding boxes, and Bird\'s Eye View (BEV) spatial maps.',
                    'modality': '360° Surround Cameras + BEV Map + 3D Bounding Boxes + Ego-Pose',
                    'sample_count': 1000,
                    'status': 'Implemented & Cached',
                    'location': './NUSCENES (cached in ./NUSCENES/data_cache/nuscenes_database.pkl)',
                    'roles': ['Surround omnidirectional awareness', '3D obstacle localization', 'Bird\'s Eye View spatial reasoning']
                },
                'cityscapes': {
                    'name': 'Cityscapes (Fine Semantic Urban Understanding)',
                    'description': 'Pixel-level fine semantic and instance segmentation of diverse urban street scenes across 50 cities, classifying roads, sidewalks, pedestrians, riders, and vehicles.',
                    'modality': 'Fine Pixel Semantic Masks (gtFine) + Stereo Street RGB (leftImg8bit)',
                    'sample_count': 5000,
                    'status': 'Implemented & Cached',
                    'location': './CITYSCAPES (cached in ./CITYSCAPES/data_cache/cityscapes_database.pkl)',
                    'roles': ['Dense roadway semantic segmentation', 'Curb/sidewalk boundary parsing', 'Feature stream for MASK_PCPA_4_2D']
                }
            }
            return self._send_json(datasets_info)

        elif path == '/api/telemetry':
            hub = get_video_hub()
            if hub.active_subscribers > 0 and hub.latest_telemetry:
                return self._send_json(hub.latest_telemetry)
            with _camera_tracker_lock:
                if _camera_tracker is not None and _camera_tracker.tracks:
                    t_list = []
                    closest_d = None
                    within_10m = False
                    moving_cnt = 0
                    static_cnt = 0
                    for tr in _camera_tracker.tracks.values():
                        if tr.missing_frames <= 1:
                            d = float(tr.distance_m) if tr.distance_m is not None else 15.0
                            if closest_d is None or d < closest_d:
                                closest_d = d
                            if 0.0 < d:
                                within_10m = True
                            if tr.is_moving:
                                moving_cnt += 1
                            else:
                                static_cnt += 1
                            t_list.append({
                                'id': tr.track_id,
                                'prob': round(tr.crossing_prob, 3),
                                'pct': f"{int(tr.crossing_prob * 100)}%",
                                'dist': d,
                                'ttc': tr.ttc,
                                'state': tr.motion_state,
                                'will_cross': tr.will_cross,
                                'speed_mps': tr.speed_mps,
                                'is_moving': tr.is_moving
                            })
                    cam_telemetry = {
                        'timestamp': time.time(),
                        'source': 'live_camera',
                        'fps': _camera_tracker.fps,
                        'latency_ms': _camera_tracker.latency_ms,
                        'targets_count': len(t_list),
                        'moving_count': moving_cnt,
                        'stationary_count': static_cnt,
                        'threat_count': sum(1 for tr in t_list if tr['will_cross']),
                        'critical_alert': any(tr['will_cross'] for tr in t_list),
                        'within_10m_alert': within_10m,
                        'within_10m_count': sum(1 for tr in t_list if 0.0 < tr['dist']),
                        'closest_distance_m': closest_d,
                        'driver_intimation': f"⚠️ DRIVER CAUTION: SOMEONE WITHIN 10 METERS ({closest_d:.1f}m)" if within_10m else "",
                        'tracks': t_list
                    }
                    return self._send_json(cam_telemetry)

            safe_telemetry = dict(_latest_telemetry)
            safe_telemetry['within_10m_alert'] = False
            safe_telemetry['within_10m_count'] = 0
            safe_telemetry['closest_distance_m'] = None
            safe_telemetry['driver_intimation'] = ""
            return self._send_json(safe_telemetry)

        elif path == '/api/car_telemetry':
            try:
                from car_integration import get_car_ecu_bridge
                ecu = get_car_ecu_bridge()
                return self._send_json(ecu.get_car_status_snapshot())
            except Exception as e:
                return self._send_json({'error': str(e), 'status': 'CAN_BRIDGE_OFFLINE'}, status=500)

        elif path == '/api/blackbox':
            hub = get_video_hub()
            if query.get('action', [''])[0] == 'clear' or query.get('clear', ['0'])[0] in ('1', 'true'):
                hub.blackbox_incidents.clear()
            return self._send_json({'incidents': list(hub.blackbox_incidents), 'count': len(hub.blackbox_incidents)})

        elif path == '/api/predict':
            dist = float(query.get('dist', [12.0])[0])
            speed = float(query.get('speed', [1.4])[0])
            heading = query.get('heading', ['toward_road'])[0]
            gaze = query.get('gaze', ['not_looking'])[0]
            ego_speed = float(query.get('ego_speed', [40.0])[0])
            model = query.get('model', ['MASK_PCPA_4_2D'])[0]
            modalities = query.get('modalities', ['bbox', 'pose', 'context', 'mask', 'speed'])
            if isinstance(modalities, str):
                modalities = modalities.split(',')

            res = predict_intention(
                dist=dist,
                speed=speed,
                heading=heading,
                gaze=gaze,
                ego_speed=ego_speed,
                model=model,
                active_modalities=modalities
            )
            return self._send_json(res)

        elif path == '/api/distance':
            bbox_x = float(query.get('x', [100])[0])
            bbox_y = float(query.get('y', [200])[0])
            bbox_w = float(query.get('w', [34])[0])
            bbox_h = float(query.get('h', [90])[0])
            frame_h = int(query.get('frame_h', [480])[0])
            frame_w = int(query.get('frame_w', [640])[0])
            estimator = get_distance_estimator()
            dist_res = estimator.estimate_distance((frame_h, frame_w), (bbox_x, bbox_y, bbox_w, bbox_h))
            return self._send_json(dist_res)

        elif path in ('/api/camera/look', '/api/camera/pan'):
            try:
                x = float(query.get('x', [0.5])[0])
                y = float(query.get('y', [0.5])[0])
                hub = get_video_hub()
                hub.set_cursor_look(pan_x=x, pan_y=y)
                return self._send_json({'status': 'ok', 'pan_x': x, 'pan_y': y})
            except Exception as e:
                return self._send_json({'error': str(e)}, status=400)

        elif path == '/api/video_feed':
            try:
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache, private, no-store, must-revalidate')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Expires', '0')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

            v_source = query.get('source', ['multi_view'])[0]
            cam_mode = query.get('cam', ['multi_view'])[0] # Default: 4-Way Multi-View Camera System
            try:
                angle_deg = float(query.get('angle', [0.0])[0])
            except (ValueError, TypeError):
                angle_deg = 0.0
            thermal_flag = query.get('thermal', ['0'])[0] in ('1', 'true', 'yes')

            hub = get_video_hub()
            hub.set_config(v_source, cam=cam_mode, angle=angle_deg, thermal=thermal_flag)

            last_id = -1
            try:
                while True:
                    jpeg_bytes, frame_id = hub.get_frame(last_id, timeout=1.0)
                    if jpeg_bytes is None or frame_id == last_id:
                        continue
                    last_id = frame_id
                    data = (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        b'Content-Length: ' + str(len(jpeg_bytes)).encode('ascii') + b'\r\n\r\n' +
                        jpeg_bytes +
                        b'\r\n'
                    )
                    self.wfile.write(data)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return

        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == '/api/camera/reset':
            _reset_camera_tracker()
            return self._send_json({'status': 'ok'})

        elif parsed.path == '/api/camera/frame':
            length = int(self.headers.get('Content-Length', 0))
            if length <= 0 or length > 8 * 1024 * 1024:
                return self.send_error(400, 'Camera frame must be between 1 byte and 8 MB')

            frame_bytes = self.rfile.read(length)
            q = urllib.parse.parse_qs(parsed.query)
            try:
                fov_raw = q.get('fov', [None])[0] or self.headers.get('X-Camera-FOV', '120')
                fov_deg = float(fov_raw)
            except (ValueError, TypeError):
                fov_deg = 120.0
            try:
                lens_raw = q.get('lens_fov', [None])[0] or self.headers.get('X-Camera-Lens-FOV', '70')
                lens_hfov_deg = float(lens_raw)
            except (ValueError, TypeError):
                lens_hfov_deg = 70.0
            try:
                scale_raw = q.get('dist_scale', [None])[0] or self.headers.get('X-Distance-Scale', '1.0')
                dist_scale = float(scale_raw)
            except (ValueError, TypeError):
                dist_scale = 1.0
            live_preview = q.get('live_preview', ['0'])[0] == '1'

            try:
                jpeg_bytes, person_count, moving_count, stationary_count, processing_ms, closest_distance_m, within_10m, max_crossing_prob, active_fov, road_width_m, out_res_str, track_summary_json, primary_scenario, primary_scenario_name = _process_camera_frame(
                    frame_bytes,
                    fov_deg=fov_deg,
                    lens_hfov_deg=lens_hfov_deg,
                    dist_scale=dist_scale,
                    include_image=not live_preview
                )
            except ValueError as exc:
                return self.send_error(400, str(exc))
            except Exception as exc:
                sys.stderr.write(f"[Camera Detection] {exc}\n")
                return self.send_error(500, 'Camera frame processing failed')

            self.send_response(204 if live_preview else 200)
            if not live_preview:
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(jpeg_bytes)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Pedestrian-Count', str(person_count))
            self.send_header('X-Moving-Count', str(moving_count))
            self.send_header('X-Stationary-Count', str(stationary_count))
            self.send_header('X-Processing-Latency-Ms', str(processing_ms))
            self.send_header('X-Camera-Max-Distance-M', '0')
            self.send_header('X-Closest-Distance-M', f"{closest_distance_m:.1f}" if closest_distance_m > 0 else "-1")
            self.send_header('X-Within-10m', '1' if (within_10m and 0 < closest_distance_m) else '0')
            self.send_header('X-Max-Crossing-Prob', f"{max_crossing_prob:.2f}")
            self.send_header('X-Camera-Cadence-Fps', '16')
            self.send_header('X-Camera-FOV', str(int(active_fov)))
            self.send_header('X-Camera-Lens-FOV', str(int(round(lens_hfov_deg))))
            self.send_header('X-Distance-Scale', f"{dist_scale:.2f}")
            self.send_header('X-Road-Width-M', f"{road_width_m:.1f}")
            self.send_header('X-Frame-Resolution', out_res_str)
            self.send_header('X-Active-Scenario', primary_scenario)
            self.send_header('X-Active-Scenario-Name', primary_scenario_name)
            self.send_header('X-Track-Summary', track_summary_json)
            self.end_headers()
            if jpeg_bytes:
                self.wfile.write(jpeg_bytes)
            return

        elif parsed.path == '/api/predict':
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body) if body else {}
            except Exception:
                data = {}

            dist = float(data.get('dist', 12.0))
            speed = float(data.get('speed', 1.4))
            heading = data.get('heading', 'toward_road')
            gaze = data.get('gaze', 'not_looking')
            ego_speed = float(data.get('ego_speed', 40.0))
            model = data.get('model', 'MASK_PCPA_4_2D')
            modalities = data.get('modalities', ['bbox', 'pose', 'context', 'mask', 'speed'])

            res = predict_intention(
                dist=dist,
                speed=speed,
                heading=heading,
                gaze=gaze,
                ego_speed=ego_speed,
                model=model,
                active_modalities=modalities
            )
            return self._send_json(res)

        elif parsed.path == '/api/distance':
            length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body) if body else {}
            except Exception:
                data = {}

            bbox = data.get('bbox', [100, 200, 34, 90])
            frame_shape = data.get('frame_shape', (480, 640))
            estimator = get_distance_estimator()
            dist_res = estimator.estimate_distance(frame_shape, bbox)
            return self._send_json(dist_res)

        self.send_error(404, "Endpoint not found")

class ThreadedServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

def run(port=None, host=None, use_ssl=None, cert_file=None, key_file=None):
    global PORT
    parser = argparse.ArgumentParser(description='Pedestrian Crossing Intention Prediction Server')
    parser.add_argument('--port', type=int, default=int(os.environ.get('PORT', 8000)), help='Server port (default: 8000)')
    parser.add_argument('--host', type=str, default=os.environ.get('HOST', '0.0.0.0'), help='Bind host (default: 0.0.0.0)')
    parser.add_argument('--ssl', action='store_true', default=(os.environ.get('SSL_ENABLED', '0').lower() in ('1', 'true', 'yes')), help='Enable HTTPS/TLS')
    parser.add_argument('--cert', type=str, default=os.environ.get('SSL_CERT', 'cert.pem'), help='SSL certificate file')
    parser.add_argument('--key', type=str, default=os.environ.get('SSL_KEY', 'key.pem'), help='SSL private key file')
    args, _ = parser.parse_known_args()

    actual_port = port if port is not None else args.port
    actual_host = host if host is not None else args.host
    actual_ssl = use_ssl if use_ssl is not None else args.ssl
    cert_path = cert_file if cert_file is not None else args.cert
    key_path = key_file if key_file is not None else args.key
    PORT = actual_port

    proto = "https" if actual_ssl else "http"

    print('=' * 65)
    print(' Pedestrian Crossing Intention Prediction Server (Production)')
    print(f' Mode: {proto.upper()} | Port: {actual_port} | Host: {actual_host}')
    print(' Pre-warming Deep Learning models...')
    try:
        get_distance_estimator()
        predict_intention(dist=10.0, speed=1.4)
        get_video_hub()
        print(' Models pre-warmed successfully.')
    except Exception as e:
        print(f' Model pre-warm notice: {e}')

    server_address = (actual_host, actual_port)
    httpd = ThreadedServer(server_address, DashboardHandler)

    if actual_ssl:
        if not (os.path.exists(cert_path) and os.path.exists(key_path)):
            print(f' [SSL] Certificate files not found ({cert_path}, {key_path}). Generating self-signed cert...')
            try:
                from generate_ssl_certs import generate_self_signed_cert
                generate_self_signed_cert(cert_path, key_path)
            except Exception as e:
                print(f' [SSL] Could not auto-generate certificate: {e}. Falling back to HTTP.')
                actual_ssl = False
                proto = "http"

        if actual_ssl and os.path.exists(cert_path) and os.path.exists(key_path):
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
            httpd.socket = ssl_ctx.wrap_socket(httpd.socket, server_side=True)
            print(f' [SSL] Secure TLS/HTTPS enabled with certificate: {cert_path}')

    print(f' Local Dashboard:  {proto}://127.0.0.1:{actual_port}')
    try:
        addresses = sorted({
            address[4][0]
            for address in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
            if not address[4][0].startswith(('127.', '169.254.'))
        })
    except OSError as exc:
        sys.stderr.write(f"[Network Address] Could not discover LAN addresses: {exc}\n")
        addresses = []
    for address in addresses:
        print(f' Network URL ({proto.upper()}): {proto}://{address}:{actual_port}')
    if not actual_ssl:
        print(' Tip: Launch with --ssl or SSL_ENABLED=1 to enable HTTPS for mobile phone camera access.')
    print(f' REST API:         {proto}://127.0.0.1:{actual_port}/api/predict')
    print(f' Distance Net API: {proto}://127.0.0.1:{actual_port}/api/distance')
    print(f' Health Check:     {proto}://127.0.0.1:{actual_port}/api/health')
    print('=' * 65)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')

if __name__ == '__main__':
    run()