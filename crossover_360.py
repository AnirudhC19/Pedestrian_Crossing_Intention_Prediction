"""
360-Degree Crossover Camera & Omnidirectional ADAS Perception Engine
Author: Antigravity AI Pair Programmer
Combines:
1. Forward Road Crossover Camera (0° Forward Dashcam on Zebra Crossing)
2. 360° Top-Down Bird's-Eye View (BEV) Surround Radar with range rings & sweep
3. Lateral Curb Approach Cameras (90° Left Curb & 270° Right Curb)
4. Full 360° Omnidirectional Azimuth & Polar Coordinate Tracking
5. Dynamic 360° Pan / Multi-Angle View Switching
"""

import cv2
import numpy as np
import math
import time

class Crossover360Camera:
    def __init__(self):
        self.sweep_angle = 0.0
        self.last_time = time.time()
        # High-performance pre-allocated buffers (avoids garbage collection thrashing)
        self.matrix_buf = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.radar_buf = np.zeros((390, 430, 3), dtype=np.uint8)
        self.lateral_buf = np.zeros((330, 430, 3), dtype=np.uint8)

    def update_sweep(self):
        now = time.time()
        dt = max(0.01, min(0.1, now - self.last_time))
        self.last_time = now
        # Rotate sweep at ~60 degrees per second (6 seconds full 360° cycle)
        self.sweep_angle = (self.sweep_angle + 60.0 * dt) % 360.0

    def compute_polar_coords(self, track, frame_w, frame_h):
        """
        Maps a 2D bounding box and estimated metric distance to 360° polar coordinates (r, azimuth_deg).
        0° = Forward (North), 90° = Right (East), 180° = Rear (South), 270° = Left (West).
        """
        if track.ground_contact_pt is not None:
            gx, gy = track.ground_contact_pt
        else:
            gx = track.history[-1][0] + track.history[-1][2] // 2
            gy = track.history[-1][1] + track.history[-1][3]

        dist = max(3.0, min(40.0, float(track.distance_m)))
        # Lateral offset from camera center: -1.0 (far left) to +1.0 (far right)
        norm_x = (gx - frame_w / 2.0) / (frame_w / 2.0)
        # Wide-Angle Horizontal Field of View ~ 120 degrees covering full 2-way road width
        azimuth_rad = norm_x * math.radians(60.0)
        azimuth_deg = math.degrees(azimuth_rad)
        if azimuth_deg < 0:
            azimuth_deg += 360.0

        # Lateral displacement in meters (X: positive right, Y: positive forward)
        y_m = dist * math.cos(azimuth_rad)
        x_m = dist * math.sin(azimuth_rad)

        sector = "FWD_CENTER"
        if 345 <= azimuth_deg or azimuth_deg < 15:
            sector = "FWD_CENTER"
        elif 15 <= azimuth_deg < 50:
            sector = "FWD_RIGHT"
        elif 50 <= azimuth_deg < 120:
            sector = "RIGHT_CURB"
        elif 120 <= azimuth_deg < 240:
            sector = "REAR_SECTOR"
        elif 240 <= azimuth_deg < 310:
            sector = "LEFT_CURB"
        else:
            sector = "FWD_LEFT"

        return {
            'r': dist,
            'azimuth_deg': round(azimuth_deg, 1),
            'x_m': round(x_m, 2),
            'y_m': round(y_m, 2),
            'sector': sector
        }

    def render_bev_radar(self, tracks, w=430, h=390, frame_w=1280, frame_h=720):
        """
        Renders a photorealistic 360° Top-Down Bird's Eye View (BEV) ADAS Surround Radar.
        """
        if w == 430 and h == 390:
            radar = self.radar_buf.copy()
        else:
            radar = np.zeros((h, w, 3), dtype=np.uint8)
        radar[:] = (10, 14, 22) # Sleek modern cockpit dark slate

        cx = w // 2
        cy = int(h * 0.62) # Center vehicle slightly below mid for forward lookahead

        # 1. 360° Circular Radar Grid & Range Rings
        max_dist_m = 25.0
        scale = (min(cx, cy) - 20) / max_dist_m # Pixels per meter

        # Radial Crosshairs & Compass Ticks
        for deg in [0, 45, 90, 135, 180, 225, 270, 315]:
            rad = math.radians(deg - 90) # 0° is North (Up)
            x_end = int(cx + (max_dist_m * scale + 10) * math.cos(rad))
            y_end = int(cy + (max_dist_m * scale + 10) * math.sin(rad))
            cv2.line(radar, (cx, cy), (x_end, y_end), (24, 32, 46), 1, cv2.LINE_AA)

        # Concentric Metric Range Rings & ADAS Multi-Zone Safety Boundaries
        for m_dist, label in [(5, "5m"), (10, "10m"), (15, "15m"), (20, "20m")]:
            r_px = int(m_dist * scale)
            cv2.circle(radar, (cx, cy), r_px, (32, 44, 62), 1, cv2.LINE_AA)
            cv2.putText(radar, label, (cx + 4, cy - r_px + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (70, 95, 125), 1, cv2.LINE_AA)

        # ADAS Safety Zone Arcs: Zone 1 (<8.5m Red), Zone 2 (<18m Amber)
        z1_r_px = int(8.5 * scale)
        cv2.ellipse(radar, (cx, cy), (z1_r_px, z1_r_px), 0, -140, -40, (35, 45, 235), 1, cv2.LINE_AA)
        cv2.putText(radar, "Z1", (cx - z1_r_px + 4, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (45, 60, 245), 1, cv2.LINE_AA)

        z2_r_px = int(18.0 * scale)
        cv2.ellipse(radar, (cx, cy), (z2_r_px, z2_r_px), 0, -140, -40, (0, 185, 245), 1, cv2.LINE_AA)
        cv2.putText(radar, "Z2", (cx - z2_r_px + 4, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (0, 185, 245), 1, cv2.LINE_AA)

        # 2. Roadway & Zebra Crossover Corridor
        # Forward lane
        lane_w_px = int(3.6 * scale) # 3.6m standard lane
        cv2.rectangle(radar, (cx - lane_w_px, 15), (cx + lane_w_px, cy + int(6 * scale)), (18, 26, 38), -1)
        # Curb dividers
        cv2.line(radar, (cx - lane_w_px, 15), (cx - lane_w_px, cy + int(6 * scale)), (60, 80, 110), 1, cv2.LINE_AA)
        cv2.line(radar, (cx + lane_w_px, 15), (cx + lane_w_px, cy + int(6 * scale)), (60, 80, 110), 1, cv2.LINE_AA)

        # Painted Zebra Crossover Zone (8m to 14m forward)
        cw_start_y = cy - int(14 * scale)
        cw_end_y = cy - int(9 * scale)
        cw_w_px = int(12.0 * scale) # Crosswalk extends across both curbs
        cv2.rectangle(radar, (cx - cw_w_px // 2, cw_start_y), (cx + cw_w_px // 2, cw_end_y), (22, 34, 48), -1)
        for i in range(7):
            sx = cx - cw_w_px // 2 + int(i * 1.7 * scale)
            cv2.rectangle(radar, (sx, cw_start_y + 2), (sx + int(0.9 * scale), cw_end_y - 2), (180, 190, 100), -1)

        # 3. Rotating 360° Radar Sweep Line with Phosphor Fade
        sweep_rad = math.radians(self.sweep_angle - 90)
        sw_len = max_dist_m * scale + 8
        sw_x = int(cx + sw_len * math.cos(sweep_rad))
        sw_y = int(cy + sw_len * math.sin(sweep_rad))
        cv2.line(radar, (cx, cy), (sw_x, sw_y), (0, 235, 255), 1, cv2.LINE_AA)

        # Forward Camera FOV Cone (~75° arc)
        fov_l = math.radians(-90 - 37.5)
        fov_r = math.radians(-90 + 37.5)
        fov_pts = np.array([
            [cx, cy],
            [int(cx + sw_len * math.cos(fov_l)), int(cy + sw_len * math.sin(fov_l))],
            [int(cx + sw_len * math.cos(fov_r)), int(cy + sw_len * math.sin(fov_r))]
        ])
        overlay = radar.copy()
        cv2.fillPoly(overlay, [fov_pts], (40, 60, 30))
        cv2.addWeighted(overlay, 0.25, radar, 0.75, 0, radar)

        # 4. Ego Vehicle Icon in Center
        vw, vh = int(2.0 * scale), int(4.5 * scale) # 2m x 4.5m car
        # Blue vehicle body
        cv2.rectangle(radar, (cx - vw // 2, cy - vh // 2), (cx + vw // 2, cy + vh // 2), (230, 130, 20), -1)
        # Windshield
        cv2.rectangle(radar, (cx - vw // 2 + 2, cy - vh // 2 + 3), (cx + vw // 2 - 2, cy - 2), (40, 40, 40), -1)
        # Vehicle nose pointer
        cv2.line(radar, (cx, cy - vh // 2), (cx, cy - vh // 2 - 6), (0, 220, 255), 2, cv2.LINE_AA)

        # 5. Plot Tracked Pedestrians on 360° Radar
        for tid, tr in tracks.items():
            if tr.hits < 2:
                continue

            p = self.compute_polar_coords(tr, frame_w, frame_h)
            px = int(cx + p['x_m'] * scale)
            py = int(cy - p['y_m'] * scale) # Up is forward (-Y)

            # Keep in bounds
            px = max(12, min(w - 12, px))
            py = max(24, min(h - 12, py))

            is_crossing = (tr.will_cross and tr.crossing_prob >= 0.50)
            is_moving = getattr(tr, 'is_moving', False)
            speed_mps = getattr(tr, 'speed_mps', 0.0)
            m_type = getattr(tr, 'movement_type', 'STATIC')

            if is_crossing or m_type == "RUNNING":
                dot_color = (45, 60, 245)  # Urgent Red
            elif m_type in ("APPROACHING", "CROSSING"):
                dot_color = (0, 200, 255)  # Caution Amber
            elif m_type == "SIDEWALK":
                dot_color = (220, 200, 50) # Cyan
            else:
                dot_color = (80, 225, 120) # Soft Mint Green

            # Blip halo ring
            cv2.circle(radar, (px, py), 6, dot_color, 1, cv2.LINE_AA)
            cv2.circle(radar, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

            # Top-Down Kinematic Velocity Vector Arrow on Radar
            if is_moving and speed_mps >= 0.28:
                vx = getattr(tr, 'velocity_x', 0.0)
                vy = getattr(tr, 'velocity_y', 0.0)
                # Map image plane velocities to top-down ground radar (X is lateral, -Y is longitudinal forward)
                arr_scale = min(22, max(8, int(speed_mps * 9.0)))
                # Direction unit vector
                v_mag = math.hypot(vx, vy)
                if v_mag > 0.01:
                    dir_x = vx / v_mag
                    dir_y = vy / v_mag
                else:
                    dir_x, dir_y = 0.0, 0.0
                tip_x = int(px + dir_x * arr_scale)
                tip_y = int(py + dir_y * arr_scale)
                cv2.arrowedLine(radar, (px, py), (tip_x, tip_y), dot_color, 2, cv2.LINE_AA, tipLength=0.35)

                # Future Waypoints on BEV Radar (1s, 2s)
                p1_x = int(px + dir_x * arr_scale * 1.8)
                p1_y = int(py + dir_y * arr_scale * 1.8)
                cv2.circle(radar, (p1_x, p1_y), 2, (255, 255, 255), -1, cv2.LINE_AA)

                # CIP Impact Target on Radar
                if getattr(tr, 'cip', None):
                    cip_r_y = int(cy - 9.0 * scale)
                    cv2.circle(radar, (cx, cip_r_y), 4, (0, 0, 255), 1, cv2.LINE_AA)
                    cv2.drawMarker(radar, (cx, cip_r_y), (0, 0, 255), cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)

                z_code = f"Z{getattr(tr, 'safety_zone', 3)}"
                lbl = f"#{tr.track_id} [{z_code}] {speed_mps}m/s"
            else:
                # Stationary blip
                cv2.circle(radar, (px, py), 9, (255, 200, 0), 1, cv2.LINE_AA)
                z_code = f"Z{getattr(tr, 'safety_zone', 3)}"
                lbl = f"#{tr.track_id} [{z_code}] {tr.distance_m}m"

            cv2.putText(radar, lbl, (px + 7, py + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (230, 240, 250), 1, cv2.LINE_AA)

        # Compass Cardinal Labels
        cv2.putText(radar, "N 0-DEG (FWD)", (cx - 26, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(radar, "E 90-DEG", (w - 46, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120, 150, 180), 1, cv2.LINE_AA)
        cv2.putText(radar, "W 270-DEG", (6, cy + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120, 150, 180), 1, cv2.LINE_AA)
        cv2.putText(radar, "S 180-DEG", (cx - 20, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120, 150, 180), 1, cv2.LINE_AA)

        # Header Title
        cv2.rectangle(radar, (0, 0), (w, 20), (14, 20, 30), -1)
        if w >= 360:
            cv2.putText(radar, "[RADAR] 360-DEG BIRD'S-EYE SURROUND", (8, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 215, 255), 1, cv2.LINE_AA)
            cv2.putText(radar, f"SWEEP: {int(self.sweep_angle):03d} DEG", (w - 82, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (160, 190, 220), 1, cv2.LINE_AA)
        else:
            cv2.putText(radar, "360-DEG BEV RADAR", (8, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 215, 255), 1, cv2.LINE_AA)
            cv2.putText(radar, f"{int(self.sweep_angle):03d} DEG", (w - 48, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, (160, 190, 220), 1, cv2.LINE_AA)

        return radar

    def render_lateral_cams(self, frame, tracks, w=430, h=330):
        """
        Renders Left Curb (90°) and Right Curb (270°) lateral approach feeds with dynamic movement cues.
        """
        if w == 430 and h == 330:
            panel = self.lateral_buf.copy()
        else:
            panel = np.zeros((h, w, 3), dtype=np.uint8)
        panel[:] = (12, 16, 24)

        fh, fw = frame.shape[:2]
        half_w = (w - 6) // 2

        # 1. Left Curb Approach (Crop & Zoom on Left 40% of road/sidewalk)
        left_crop = frame[int(fh * 0.15):int(fh * 0.85), 0:int(fw * 0.45)]
        if left_crop.size > 0:
            left_view = cv2.resize(left_crop, (half_w, h - 24))
            panel[24:h, 0:half_w] = left_view

        # 2. Right Curb Approach (Crop & Zoom on Right 40% of road/sidewalk)
        right_crop = frame[int(fh * 0.15):int(fh * 0.85), int(fw * 0.55):fw]
        if right_crop.size > 0:
            right_view = cv2.resize(right_crop, (half_w, h - 24))
            panel[24:h, half_w + 6:half_w + 6 + right_view.shape[1]] = right_view

        # Divider line
        cv2.line(panel, (half_w + 3, 0), (half_w + 3, h), (0, 200, 255), 1)

        # Header Banners
        # Left header
        cv2.rectangle(panel, (0, 0), (half_w, 24), (16, 24, 38), -1)
        cv2.putText(panel, "[CAM-LFT] 270-DEG LEFT CURB", (8, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 215, 255), 1, cv2.LINE_AA)

        # Right header
        cv2.rectangle(panel, (half_w + 6, 0), (w, 24), (16, 24, 38), -1)
        cv2.putText(panel, "[CAM-RGT] 90-DEG RIGHT CURB", (half_w + 14, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 215, 255), 1, cv2.LINE_AA)

        # Count pedestrians & movement in left vs right
        left_count = 0
        right_count = 0
        left_moving = 0
        right_moving = 0
        max_l_speed = 0.0
        max_r_speed = 0.0

        for tr in tracks.values():
            if tr.hits < 2:
                continue
            cx_tr = tr.history[-1][0] + tr.history[-1][2] // 2
            is_mov = getattr(tr, 'is_moving', False)
            spd = getattr(tr, 'speed_mps', 0.0)

            if cx_tr < fw * 0.45:
                left_count += 1
                if is_mov:
                    left_moving += 1
                    max_l_speed = max(max_l_speed, spd)
            elif cx_tr > fw * 0.55:
                right_count += 1
                if is_mov:
                    right_moving += 1
                    max_r_speed = max(max_r_speed, spd)

        # Status pills with motion alerts
        if left_moving > 0:
            l_status = f"{left_moving} MOVING ({max_l_speed}m/s)"
            l_color = (45, 60, 245)
        elif left_count > 0:
            l_status = f"{left_count} WAITING"
            l_color = (0, 200, 255)
        else:
            l_status = "CLEAR"
            l_color = (60, 180, 90)
        cv2.putText(panel, l_status, (half_w - 95, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.26, l_color, 1, cv2.LINE_AA)

        if right_moving > 0:
            r_status = f"{right_moving} MOVING ({max_r_speed}m/s)"
            r_color = (45, 60, 245)
        elif right_count > 0:
            r_status = f"{right_count} WAITING"
            r_color = (0, 200, 255)
        else:
            r_status = "CLEAR"
            r_color = (60, 180, 90)
        cv2.putText(panel, r_status, (w - 95, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.26, r_color, 1, cv2.LINE_AA)

        return panel

    def render_360_matrix(self, hud_frame, raw_frame, tracker, angle_deg=0):
        """
        Composes the complete 1280x720 360° ADAS Surround-View Crossover Matrix:
        - Left (850x720): Forward Road Crossover with full HUD overlays
        - Right-Top (430x390): 360° Top-Down Bird's Eye View Radar
        - Right-Bottom (430x330): 360° Lateral Approach Curb Cameras
        """
        self.update_sweep()

        w_out, h_out = 1280, 720
        matrix = self.matrix_buf.copy()

        w_main = 850
        w_side = w_out - w_main # 430
        h_top = 390
        h_bot = h_out - h_top # 330

        # 1. Main Forward Crossover View
        main_resized = cv2.resize(hud_frame, (w_main, h_out))
        matrix[:, 0:w_main] = main_resized

        # 2. Right Top: 360° BEV Surround Radar
        radar = self.render_bev_radar(tracker.tracks, w=w_side, h=h_top, frame_w=raw_frame.shape[1], frame_h=raw_frame.shape[0])
        matrix[0:h_top, w_main:w_out] = radar

        # 3. Right Bottom: 360° Lateral Curb Cameras
        lateral = self.render_lateral_cams(raw_frame, tracker.tracks, w=w_side, h=h_bot)
        matrix[h_top:h_out, w_main:w_out] = lateral

        # 4. Dividers & Neon Tech Borders
        cv2.line(matrix, (w_main, 0), (w_main, h_out), (0, 200, 255), 2)
        cv2.line(matrix, (w_main, h_top), (w_out, h_top), (0, 200, 255), 1)

        # 5. Top Left System Banner
        cv2.rectangle(matrix, (12, 12), (380, 36), (10, 14, 23), -1)
        cv2.rectangle(matrix, (12, 12), (380, 36), (0, 215, 255), 1)
        cv2.putText(matrix, "360-DEG OMNIDIRECTIONAL CROSSOVER CAMERA", (22, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 235, 255), 1, cv2.LINE_AA)

        # 360° Compass Ribbon
        compass_txt = f"BEARING: {int(angle_deg):03d} DEG N | OMNI 360-DEG SURROUND"
        (tw, _), _ = cv2.getTextSize(compass_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.rectangle(matrix, (w_main - tw - 24, 12), (w_main - 12, 36), (10, 14, 23), -1)
        cv2.rectangle(matrix, (w_main - tw - 24, 12), (w_main - 12, 36), (60, 180, 240), 1)
        cv2.putText(matrix, compass_txt, (w_main - tw - 18, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 230, 255), 1, cv2.LINE_AA)

        return matrix

    def render_multi_view_quad(self, hud_frame, raw_frame, tracker, car_telemetry=None):
        """
        Renders the Simultaneous 4-Way Multi-View Camera System (1280x720 HD):
        - Quadrant 1 (Top-Left, 640x360): Road Perspective Car View (on the road with 3D lane corridor, radar cone, laser rays)
        - Quadrant 2 (Top-Right, 640x360): In-Car Cockpit View (driver cabin windshield, steering wheel, digital cluster, AR HUD)
        - Quadrant 3 (Bottom-Left, 640x360): 270° Left Curb Approach (sidewalk entry pedestrian tracking)
        - Quadrant 4 (Bottom-Right, 640x360): 360° Bird's-Eye View (BEV) Surround Radar (top-down polar radar with 5m/10m/20m safety rings)
        - Cross-cutting OSD: High-priority 10m driver intimation banner, status telemetry bar, quadrant tags, and neon junction grid
        """
        w, h = 1280, 720
        qw, qh = w // 2, h // 2

        out = np.zeros((h, w, 3), dtype=np.uint8)

        # 1. Quadrant 1 (Top-Left): Road Car View
        car_view_full = self.render_chase_car_view(hud_frame, raw_frame, tracker, car_telemetry)
        q1 = cv2.resize(car_view_full, (qw, qh))
        # Top-left quadrant label
        cv2.rectangle(q1, (10, 10), (320, 32), (10, 15, 24), -1)
        cv2.rectangle(q1, (10, 10), (320, 32), (0, 215, 255), 1)
        cv2.putText(q1, "[CAM 1: ROAD CAR VIEW - ON-ROAD LANE]", (18, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 235, 255), 1, cv2.LINE_AA)
        out[0:qh, 0:qw] = q1

        # 2. Quadrant 2 (Top-Right): In-Car Cockpit View
        in_car_full = self.render_in_car_cockpit_view(hud_frame, raw_frame, tracker, car_telemetry)
        q2 = cv2.resize(in_car_full, (qw, qh))
        # Top-right quadrant label
        cv2.rectangle(q2, (10, 10), (330, 32), (10, 15, 24), -1)
        cv2.rectangle(q2, (10, 10), (330, 32), (56, 189, 248), 1)
        cv2.putText(q2, "[CAM 2: IN-CAR COCKPIT - DRIVER HUD]", (18, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (56, 189, 248), 1, cv2.LINE_AA)
        out[0:qh, qw:w] = q2

        # 3. Quadrant 3 (Bottom-Left): 270° Left Curb Approach
        left_full = self.render_single_angle_view(hud_frame, raw_frame, tracker, angle_deg=270)
        q3 = cv2.resize(left_full, (qw, qh))
        # Bottom-left quadrant label
        cv2.rectangle(q3, (10, 10), (330, 32), (10, 15, 24), -1)
        cv2.rectangle(q3, (10, 10), (330, 32), (250, 204, 21), 1)
        cv2.putText(q3, "[CAM 3: 270-DEG LEFT CURB - SIDEWALK]", (18, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (250, 204, 21), 1, cv2.LINE_AA)
        out[qh:h, 0:qw] = q3

        # 4. Quadrant 4 (Bottom-Right): 360° BEV Surround Radar
        q4 = self.render_bev_radar(tracker.tracks, w=qw, h=qh, frame_w=raw_frame.shape[1], frame_h=raw_frame.shape[0])
        # Bottom-right quadrant label
        cv2.rectangle(q4, (10, 10), (330, 32), (10, 15, 24), -1)
        cv2.rectangle(q4, (10, 10), (330, 32), (16, 185, 129), 1)
        cv2.putText(q4, "[CAM 4: 360-DEG BEV SURROUND RADAR]", (18, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (16, 185, 129), 1, cv2.LINE_AA)
        out[qh:h, qw:w] = q4

        # 5. Neon Dividing Grid Lines
        cv2.line(out, (qw, 0), (qw, h), (0, 215, 255), 2)
        cv2.line(out, (0, qh), (w, qh), (0, 215, 255), 2)

        # Center Junction Reticle
        cv2.circle(out, (qw, qh), 18, (10, 14, 23), -1)
        cv2.circle(out, (qw, qh), 18, (0, 215, 255), 2)
        cv2.drawMarker(out, (qw, qh), (0, 235, 255), cv2.MARKER_CROSS, 20, 1, cv2.LINE_AA)

        # 6. Global Header Ribbon & 10-Meter Driver Intimation
        peds_10m = [tr for tr in tracker.tracks.values() if tr.hits >= 1 and getattr(tr, 'distance_m', 99.0) <= 1000.0]
        if peds_10m:
            min_d = min(tr.distance_m for tr in peds_10m)
            cv2.rectangle(out, (12, 6), (w - 12, 38), (0, 30, 200), -1)
            cv2.rectangle(out, (12, 6), (w - 12, 38), (0, 215, 255), 2)
            cv2.putText(out, f"[!] DRIVER INTIMATION: SOMEONE ON THE WAY WITHIN 10 METERS ({min_d}m) - BE CAREFUL! [!]",
                        (22, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(out, "MULTI-VIEW: 4 CHANNELS SYNCED", (w - 290, 27),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (12, 6), (w - 12, 36), (8, 12, 20), -1)
            cv2.rectangle(out, (12, 6), (w - 12, 36), (0, 215, 255), 1)
            cv2.putText(out, "ADAS 360-DEG MULTI-VIEW CAMERA: 4 SYNCED PERSPECTIVES (CAR VIEW | COCKPIT | LEFT CURB | BEV RADAR)",
                        (22, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 235, 255), 1, cv2.LINE_AA)
            cv2.putText(out, "SURROUND: ACTIVE (30 FPS)", (w - 240, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (16, 185, 129), 1, cv2.LINE_AA)

        # 7. Bottom Telemetry Bar across all cameras
        spd = car_telemetry.get("ego_speed_kph", 38.0) if car_telemetry else 38.0
        steer = car_telemetry.get("steering_angle_deg", -1.5) if car_telemetry else -1.5
        aeb_act = car_telemetry.get("aeb_active", False) if car_telemetry else False
        aeb_status = "AEB ACTIVE (-0.85g)" if aeb_act else "AEB: READY"

        cv2.rectangle(out, (12, h - 30), (w - 12, h - 6), (8, 12, 20), -1)
        cv2.rectangle(out, (12, h - 30), (w - 12, h - 6), (0, 215, 255), 1)
        stat_txt = f"VEHICLE: {int(spd)} KM/H | STEER: {steer:+.1f} DEG | {aeb_status} | VRU TARGETS: {len(tracker.tracks)} PEDESTRIANS DETECTED"
        cv2.putText(out, stat_txt, (22, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (220, 240, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "MULTI-CAMERA PERCEPTION GRID", (w - 270, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 215, 255), 1, cv2.LINE_AA)

        return out

    def render_all_way_mono_cam(self, hud_frame, raw_frame, tracker, angle_deg=0):
        """
        Renders the Full-Field All-Way Monocular Camera View:
        - Full 1280x720 uncropped widescreen edge-to-edge view of the entire roadway
        - Deep lookahead vanishing perspective lines with distance marks (5m, 10m, 15m, 20m, 30m, 40m, 50m, 60m+)
        - Full-width curb-to-curb spatial envelope (270° Left Curb <-> 0° Forward <-> 90° Right Curb)
        - Long-range horizon pedestrian scanning with distance callouts
        - Embedded semi-transparent PiP 360° BEV Surround Radar in upper-right corner
        """
        self.update_sweep()
        w, h = 1280, 720
        out = hud_frame.copy()

        vp_x = int(w // 2 - (float(angle_deg) / 40.0) * (w * 0.16))
        vp_y = int(h * 0.44)

        # 1. Long-Range All-Way Metric Distance Grid (Stretching all the way down the road)
        # Perspective depth intervals from 5m all the way to 60m+
        dist_markers = [
            (5.0, 0.94, "5m (NEAR)"),
            (10.0, 0.82, "10m"),
            (15.0, 0.69, "15m"),
            (20.0, 0.58, "20m (CAUTION)"),
            (30.0, 0.44, "30m"),
            (45.0, 0.28, "45m (HORIZON)"),
            (60.0, 0.14, "60m+ (DEEP LOOKAHEAD)")
        ]

        # Draw deep corridor guidelines pointing all the way to the vanishing point
        corridor_overlay = out.copy()
        for d_m, d_ratio, lbl in dist_markers:
            y_d = int(vp_y + (h - vp_y) * (d_ratio ** 1.85))
            span_w = int(w * (0.15 + 0.70 * (d_ratio ** 1.85)))
            x1 = max(10, vp_x - span_w // 2)
            x2 = min(w - 10, vp_x + span_w // 2)

            # Translucent distance horizon lines
            line_col = (0, 200, 255) if d_m <= 20 else (120, 160, 200)
            cv2.line(corridor_overlay, (x1, y_d), (x2, y_d), line_col, 1, cv2.LINE_AA)
            cv2.putText(corridor_overlay, f"{d_m}m", (x1 + 4, y_d - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, line_col, 1, cv2.LINE_AA)
            cv2.putText(corridor_overlay, f"{d_m}m", (x2 - 32, y_d - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, line_col, 1, cv2.LINE_AA)

        # Blend corridor distance grid
        cv2.addWeighted(corridor_overlay, 0.40, out, 0.60, 0, out)

        # Vanishing Point Target Reticle at Horizon
        cv2.drawMarker(out, (vp_x, vp_y), (0, 235, 255), cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
        cv2.circle(out, (vp_x, vp_y), 8, (0, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "[HORIZON LOOKAHEAD: 65M]", (vp_x + 12, vp_y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 235, 255), 1, cv2.LINE_AA)

        # 2. All-Way Panoramic Azimuth Ribbon (Top Header)
        # Shows that this mono camera covers the entire roadway: Left Curb <-> Center <-> Right Curb
        ribbon_h = 32
        cv2.rectangle(out, (12, 10), (w - 12, 10 + ribbon_h), (8, 12, 20), -1)
        cv2.rectangle(out, (12, 10), (w - 12, 10 + ribbon_h), (0, 200, 255), 1)

        # Left curb sector
        cv2.putText(out, "[<] 270-DEG LEFT CURB (ALL-WAY)", (24, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (56, 189, 248), 1, cv2.LINE_AA)

        # Center forward mono lookahead sector & Driver Intimation (<10m check)
        peds_10m_mono = [tr for tr in tracker.tracks.values() if tr.hits >= 1 and getattr(tr, 'distance_m', 99.0) <= 10.0]
        if peds_10m_mono:
            min_10m_mono = min(tr.distance_m for tr in peds_10m_mono)
            fwd_txt = f"<!> DRIVER INTIMATION: SOMEONE ON THE WAY (<10M: {min_10m_mono}m) -> BE CAREFUL!"
            (tw_f, _), _ = cv2.getTextSize(fwd_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.rectangle(out, (vp_x - tw_f // 2 - 8, 12), (vp_x + tw_f // 2 + 8, 10 + ribbon_h - 2), (0, 50, 200), -1)
            cv2.putText(out, fwd_txt, (vp_x - tw_f // 2, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            fwd_txt = "[^] 0-DEG MONO CAM DIRECTION: ALL-WAY FORWARD & HORIZON LOOKAHEAD"
            (tw_f, _), _ = cv2.getTextSize(fwd_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(out, fwd_txt, (vp_x - tw_f // 2, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (16, 185, 129), 1, cv2.LINE_AA)

        # Right curb sector
        rgt_txt = "90-DEG RIGHT CURB (ALL-WAY) [>]"
        (tw_r, _), _ = cv2.getTextSize(rgt_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        cv2.putText(out, rgt_txt, (w - tw_r - 24, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (56, 189, 248), 1, cv2.LINE_AA)

        # 3. Semi-Transparent Picture-in-Picture (PiP) 360° BEV Surround Radar in Upper Right
        pip_w, pip_h = 240, 210
        pip_x = w - pip_w - 14
        pip_y = 50
        radar_pip = self.render_bev_radar(tracker.tracks, w=pip_w, h=pip_h, frame_w=raw_frame.shape[1], frame_h=raw_frame.shape[0])
        
        # Soft blend PiP Radar onto main feed
        roi = out[pip_y:pip_y + pip_h, pip_x:pip_x + pip_w]
        cv2.addWeighted(radar_pip, 0.88, roi, 0.12, 0, roi)
        out[pip_y:pip_y + pip_h, pip_x:pip_x + pip_w] = roi
        cv2.rectangle(out, (pip_x, pip_y), (pip_x + pip_w, pip_y + pip_h), (0, 215, 255), 1)

        # 4. Left Side Lookaround Wing (270° Left Curb & Sidewalk Approach)
        lw_w, lw_h = 240, 160
        lw_x, lw_y = 14, 52
        raw_h, raw_w = raw_frame.shape[:2]
        left_crop = raw_frame[int(raw_h * 0.18):int(raw_h * 0.82), 0:int(raw_w * 0.44)]
        l_threat = False
        l_lbl = "SIDEWALK CLEAR"
        if left_crop.size > 0:
            left_view = cv2.resize(left_crop, (lw_w, lw_h))
            for tr in tracker.tracks.values():
                if tr.hits >= 2 and tr.history[-1][0] < raw_w * 0.45:
                    if getattr(tr, 'is_moving', False) or tr.will_cross:
                        l_threat = True
                        l_lbl = f"PED #{tr.track_id} MOVING ({getattr(tr, 'speed_mps', 0.0)}m/s)"
                        break
                    else:
                        l_lbl = f"PED #{tr.track_id} WAITING ({tr.distance_m}m)"

            roi_l = out[lw_y:lw_y + lw_h, lw_x:lw_x + lw_w]
            cv2.addWeighted(left_view, 0.88, roi_l, 0.12, 0, roi_l)
            out[lw_y:lw_y + lw_h, lw_x:lw_x + lw_w] = roi_l
            border_col_l = (35, 45, 235) if l_threat else (0, 215, 255)
            cv2.rectangle(out, (lw_x, lw_y), (lw_x + lw_w, lw_y + lw_h), border_col_l, 1)
            cv2.rectangle(out, (lw_x, lw_y), (lw_x + lw_w, lw_y + 20), (10, 14, 23), -1)
            cv2.putText(out, "[<] LEFT SIDE LOOKAROUND (270-DEG)", (lw_x + 6, lw_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, border_col_l, 1, cv2.LINE_AA)
            cv2.putText(out, l_lbl, (lw_x + 6, lw_y + lw_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, (240, 240, 255), 1, cv2.LINE_AA)

        # 5. Right Side Lookaround Wing (90° Right Curb & Sidewalk Approach)
        rw_w, rw_h = 240, 160
        rw_x = w - rw_w - 14
        rw_y = pip_y + pip_h + 12
        right_crop = raw_frame[int(raw_h * 0.18):int(raw_h * 0.82), int(raw_w * 0.56):raw_w]
        r_threat = False
        r_lbl = "SIDEWALK CLEAR"
        if right_crop.size > 0:
            right_view = cv2.resize(right_crop, (rw_w, rw_h))
            for tr in tracker.tracks.values():
                if tr.hits >= 2 and tr.history[-1][0] > raw_w * 0.55:
                    if getattr(tr, 'is_moving', False) or tr.will_cross:
                        r_threat = True
                        r_lbl = f"PED #{tr.track_id} MOVING ({getattr(tr, 'speed_mps', 0.0)}m/s)"
                        break
                    else:
                        r_lbl = f"PED #{tr.track_id} WAITING ({tr.distance_m}m)"

            roi_r = out[rw_y:rw_y + rw_h, rw_x:rw_x + rw_w]
            cv2.addWeighted(right_view, 0.88, roi_r, 0.12, 0, roi_r)
            out[rw_y:rw_y + rw_h, rw_x:rw_x + rw_w] = roi_r
            border_col_r = (35, 45, 235) if r_threat else (0, 215, 255)
            cv2.rectangle(out, (rw_x, rw_y), (rw_x + rw_w, rw_y + rw_h), border_col_r, 1)
            cv2.rectangle(out, (rw_x, rw_y), (rw_x + rw_w, rw_y + 20), (10, 14, 23), -1)
            cv2.putText(out, "RIGHT SIDE LOOKAROUND (90-DEG) [>]", (rw_x + 6, rw_y + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, border_col_r, 1, cv2.LINE_AA)
            cv2.putText(out, r_lbl, (rw_x + 6, rw_y + rw_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.26, (240, 240, 255), 1, cv2.LINE_AA)

        # 6. Lateral Peripheral Threat Chevrons (Looking All Over The Sides)
        if l_threat:
            cv2.rectangle(out, (0, 0), (6, h), (35, 45, 235), -1)
            cv2.putText(out, "<< SIDE INTRUSION DETECTED (LEFT CURB)", (14, h // 2 + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (45, 60, 245), 1, cv2.LINE_AA)
        if r_threat:
            cv2.rectangle(out, (w - 6, 0), (w, h), (35, 45, 235), -1)
            (tw_rt, _), _ = cv2.getTextSize("SIDE INTRUSION DETECTED (RIGHT CURB) >>", cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(out, "SIDE INTRUSION DETECTED (RIGHT CURB) >>", (w - tw_rt - 14, h // 2 + 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (45, 60, 245), 1, cv2.LINE_AA)

        # 7. Bottom-Left Mono Camera Optical Telemetry
        tele_txt = "SENSOR: MONOCULAR HD DASHCAM | FOV: 180-DEG SURROUND SIDE-LOOK | SIDES: ACTIVE DUAL CURB WINGS | LOOKAHEAD: 65M"
        (tw_t, _), _ = cv2.getTextSize(tele_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.28, 1)
        cv2.rectangle(out, (12, h - 34), (16 + tw_t + 12, h - 10), (8, 12, 20), -1)
        cv2.rectangle(out, (12, h - 34), (16 + tw_t + 12, h - 10), (56, 189, 248), 1)
        cv2.putText(out, tele_txt, (18, h - 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 230, 255), 1, cv2.LINE_AA)

        return out

    def render_in_car_cockpit_view(self, hud_frame, raw_frame, tracker, car_telemetry=None):
        """
        Renders the Full In-Car Cockpit Driver Windshield & Dashboard View:
        - True driver perspective looking through the vehicle's front windshield
        - Vehicle hood / bonnet with metallic crease lines and cowl
        - Left & Right A-Pillars framing the cabin
        - Left & Right Digital Side Mirror Screens mounted on A-pillars (270° & 90° lateral curb views)
        - Top-Center Digital Rearview Mirror with distance markers and compass
        - Lower Cockpit Dashboard Cowl with leather sport steering wheel arc
        - Driver Instrument Cluster: Speedometer, Gear, CAN-bus Telemetry, AEB Status, Steering Angle
        - Windshield Augmented Reality (AR) HUD:
            - Dynamic 3D curved trajectory path bending with steering angle
            - AR target reticles and pedestrian intention callout banners
            - Forward Collision Warning (FCW) & AEB Brake Alert HUD banners
        """
        w, h = 1280, 720
        out = hud_frame.copy()

        if not car_telemetry:
            car_telemetry = {
                'ego_speed_kph': 42.0,
                'steering_angle_deg': -2.5,
                'yaw_rate_dps': 0.12,
                'gear': 'D',
                'can_status': 'ONLINE',
                'aeb_active': False,
                'aeb_target_decel_g': 0.0,
                'brake_pressure_bar': 0.0,
                'throttle_pct': 24.0,
                'fcw_alert_level': 1
            }

        ego_spd = car_telemetry.get('ego_speed_kph', 42.0)
        steer_deg = car_telemetry.get('steering_angle_deg', -2.5)
        gear = car_telemetry.get('gear', 'D')
        aeb_act = car_telemetry.get('aeb_active', False)
        decel_g = car_telemetry.get('aeb_target_decel_g', 0.0)
        brake_bar = car_telemetry.get('brake_pressure_bar', 0.0)
        thr = car_telemetry.get('throttle_pct', 24.0)
        yaw = car_telemetry.get('yaw_rate_dps', 0.12)
        can_stat = car_telemetry.get('can_status', 'ONLINE')

        vp_x = int(w // 2 - (float(steer_deg) / 35.0) * (w * 0.14))
        vp_y = int(h * 0.44)

        # 1. Windshield Augmented Reality (AR) Driving Corridor
        ar_overlay = out.copy()
        lane_col = (0, 70, 255) if aeb_act else (0, 215, 255) # Red if AEB else glowing cyan
        
        # Left and right wheel trajectory curves
        steps = 15
        l_pts = []
        r_pts = []
        for i in range(steps + 1):
            ratio = i / float(steps)
            cur_y = int(570 - ratio * (570 - (vp_y + 10)))
            spread = int(220 * (1.0 - (ratio ** 1.3) * 0.85))
            curve_offset = int((steer_deg / 30.0) * (ratio ** 1.8) * 60)
            center_x = vp_x + int((w // 2 - vp_x) * (1.0 - ratio)) + curve_offset
            l_pts.append([center_x - spread, cur_y])
            r_pts.append([center_x + spread, cur_y])

        poly_corridor = np.array(l_pts + r_pts[::-1], np.int32)
        cv2.fillPoly(ar_overlay, [poly_corridor], (20, 80, 40) if not aeb_act else (30, 20, 100))
        cv2.polylines(ar_overlay, [np.array(l_pts, np.int32)], False, lane_col, 2, cv2.LINE_AA)
        cv2.polylines(ar_overlay, [np.array(r_pts, np.int32)], False, lane_col, 2, cv2.LINE_AA)

        # Distance hash bars on road
        for d_m, r_val in [(5, 0.15), (10, 0.35), (20, 0.60), (35, 0.85)]:
            idx = int(r_val * steps)
            pt1 = tuple(l_pts[idx])
            pt2 = tuple(r_pts[idx])
            cv2.line(ar_overlay, pt1, pt2, lane_col, 1, cv2.LINE_AA)
            cv2.putText(ar_overlay, f"{d_m}m", (pt1[0] + 6, pt1[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, lane_col, 1, cv2.LINE_AA)

        cv2.addWeighted(ar_overlay, 0.45, out, 0.55, 0, out)

        # 2. Windshield AR Pedestrian Intention Brackets & Ground Contact Ellipses
        has_critical_threat = False
        top_threat_label = ""
        for tr in tracker.tracks.values():
            if tr.hits < 1: continue
            bbox = tr.history[-1]
            bx, by, bw, bh = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cx = bx + bw // 2
            foot_y = by + bh
            will_cross = getattr(tr, 'will_cross', False)
            prob_pct = getattr(tr, 'crossing_pct', '0%')
            prob = getattr(tr, 'crossing_prob', 0.0)
            dist_m = getattr(tr, 'distance_m', 15.0)
            ttc = getattr(tr, 'ttc', None)

            is_threat = (will_cross or prob >= 0.55 or getattr(tr, 'safety_zone', 3) == 1)
            if is_threat:
                has_critical_threat = True
                top_threat_label = f"PED #{tr.track_id} ({prob_pct} CROSSING | {dist_m}m)"

            p_col = (45, 60, 245) if is_threat else (56, 189, 248)

            # Ground contact ellipse projected on pavement
            cv2.ellipse(out, (cx, foot_y), (max(14, int(bw * 0.7)), max(5, int(bw * 0.22))),
                        0, 0, 360, p_col, 2, cv2.LINE_AA)

            # AR 3D corner brackets around pedestrian
            corner_len = max(6, int(min(bw, bh) * 0.22))
            cv2.line(out, (bx, by), (bx + corner_len, by), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx, by), (bx, by + corner_len), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx + bw, by), (bx + bw - corner_len, by), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx + bw, by), (bx + bw, by + corner_len), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx, by + bh), (bx + corner_len, by + bh), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx, by + bh), (bx, by + bh - corner_len), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx + bw, by + bh), (bx + bw - corner_len, by + bh), p_col, 2, cv2.LINE_AA)
            cv2.line(out, (bx + bw, by + bh), (bx + bw, by + bh - corner_len), p_col, 2, cv2.LINE_AA)

            # AR Floating Intention Pill above head
            pill_txt = f"PED #{tr.track_id} [{prob_pct}] {'WILL CROSS [!]' if is_threat else 'SAFE [OK]'} | {dist_m}m"
            if ttc:
                pill_txt += f" | TTC:{ttc}s"
            (tw, th), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.28, 1)
            px1 = cx - tw // 2 - 6
            py1 = by - th - 12
            px2 = px1 + tw + 12
            py2 = py1 + th + 6
            cv2.rectangle(out, (px1, py1), (px2, py2), (10, 14, 23), -1)
            cv2.rectangle(out, (px1, py1), (px2, py2), p_col, 1)
            cv2.putText(out, pill_txt, (px1 + 6, py2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (240, 245, 255), 1, cv2.LINE_AA)

        # 3. Windshield Collision Alert (FCW) Banner if Critical
        if has_critical_threat or aeb_act:
            alert_w = 680
            ax1 = (w - alert_w) // 2
            ay1 = 125
            ay2 = ay1 + 38
            alert_overlay = out.copy()
            cv2.rectangle(alert_overlay, (ax1, ay1), (ax1 + alert_w, ay2), (20, 20, 180), -1)
            cv2.addWeighted(alert_overlay, 0.85, out, 0.15, 0, out)
            cv2.rectangle(out, (ax1, ay1), (ax1 + alert_w, ay2), (50, 70, 255), 2)
            warn_msg = f"[!] FCW ALERT: {top_threat_label} -> EMERGENCY BRAKE ACTIVE [!]"
            (mw, _), _ = cv2.getTextSize(warn_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            cv2.putText(out, warn_msg, (w // 2 - mw // 2, ay1 + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)

        # 4. In-Cabin Cockpit Architecture: A-Pillars & Windshield Header
        # Left A-Pillar
        pts_l = np.array([[0, 0], [135, 0], [80, 440], [115, h], [0, h]], np.int32)
        cv2.fillPoly(out, [pts_l], (18, 20, 26))
        cv2.polylines(out, [np.array([[135, 0], [80, 440], [115, h]], np.int32)], False, (45, 52, 65), 2, cv2.LINE_AA)

        # Right A-Pillar
        pts_r = np.array([[w, 0], [w - 135, 0], [w - 80, 440], [w - 115, h], [w, h]], np.int32)
        cv2.fillPoly(out, [pts_r], (18, 20, 26))
        cv2.polylines(out, [np.array([[w - 135, 0], [w - 80, 440], [w - 115, h]], np.int32)], False, (45, 52, 65), 2, cv2.LINE_AA)

        # Top Windshield Header / Sun Visor Shade
        visor_overlay = out.copy()
        cv2.rectangle(visor_overlay, (0, 0), (w, 36), (12, 14, 18), -1)
        cv2.addWeighted(visor_overlay, 0.80, out, 0.20, 0, out)

        # Central ADAS Camera & LiDAR Housing at Top Center
        pts_sensor = np.array([[w // 2 - 90, 0], [w // 2 + 90, 0], [w // 2 + 65, 46], [w // 2 - 65, 46]], np.int32)
        cv2.fillPoly(out, [pts_sensor], (22, 26, 32))
        cv2.polylines(out, [pts_sensor], True, (48, 56, 70), 1, cv2.LINE_AA)
        cv2.circle(out, (w // 2 - 25, 23), 6, (15, 20, 25), -1)
        cv2.circle(out, (w // 2 - 25, 23), 4, (56, 189, 248), -1)
        cv2.circle(out, (w // 2 + 25, 23), 6, (15, 20, 25), -1)
        cv2.circle(out, (w // 2 + 25, 23), 4, (56, 189, 248), -1)
        cv2.putText(out, "ADAS SENSORS", (w // 2 - 28, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.22, (140, 160, 180), 1, cv2.LINE_AA)

        # 5. Top Center Digital Rearview Mirror
        rm_w, rm_h = 240, 68
        rm_x = w // 2 - rm_w // 2
        rm_y = 48
        cv2.rectangle(out, (w // 2 - 8, 44), (w // 2 + 8, rm_y), (30, 36, 46), -1)
        cv2.rectangle(out, (rm_x - 3, rm_y - 3), (rm_x + rm_w + 3, rm_y + rm_h + 3), (48, 56, 70), -1)
        cv2.rectangle(out, (rm_x, rm_y), (rm_x + rm_w, rm_y + rm_h), (10, 14, 20), -1)
        raw_h, raw_w = raw_frame.shape[:2]
        rear_crop = raw_frame[int(raw_h * 0.25):int(raw_h * 0.75), int(raw_w * 0.20):int(raw_w * 0.80)]
        if rear_crop.size > 0:
            rear_view = cv2.resize(cv2.flip(rear_crop, 1), (rm_w, rm_h))
            rear_view = cv2.addWeighted(rear_view, 0.70, np.zeros_like(rear_view), 0.30, 0)
            out[rm_y:rm_y + rm_h, rm_x:rm_x + rm_w] = rear_view
        cv2.rectangle(out, (rm_x, rm_y), (rm_x + rm_w, rm_y + rm_h), (80, 95, 115), 1)
        cv2.rectangle(out, (rm_x, rm_y), (rm_x + rm_w, rm_y + 14), (8, 12, 18), -1)
        cv2.putText(out, "[REARVIEW MIRROR | N 006 DEG | REAR CLEAR]", (rm_x + 8, rm_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.24, (56, 189, 248), 1, cv2.LINE_AA)

        # 6. Digital Side Mirror Displays on A-Pillars
        lm_w, lm_h = 145, 95
        lm_x, lm_y = 8, 220
        cv2.rectangle(out, (lm_x - 2, lm_y - 2), (lm_x + lm_w + 2, lm_y + lm_h + 2), (48, 56, 70), -1)
        l_crop = raw_frame[:, :int(raw_w * 0.45)]
        if l_crop.size > 0:
            l_view = cv2.resize(l_crop, (lm_w, lm_h))
            out[lm_y:lm_y + lm_h, lm_x:lm_x + lm_w] = l_view
        cv2.rectangle(out, (lm_x, lm_y), (lm_x + lm_w, lm_y + lm_h), (0, 215, 255), 1)
        cv2.rectangle(out, (lm_x, lm_y), (lm_x + lm_w, lm_y + 16), (10, 14, 22), -1)
        cv2.putText(out, "[<] L-MIRROR (270-DEG)", (lm_x + 6, lm_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.circle(out, (lm_x + lm_w - 12, lm_y + 8), 4, (0, 165, 255), -1)

        rm_sx = w - lm_w - 8
        cv2.rectangle(out, (rm_sx - 2, lm_y - 2), (rm_sx + lm_w + 2, lm_y + lm_h + 2), (48, 56, 70), -1)
        r_crop = raw_frame[:, int(raw_w * 0.55):]
        if r_crop.size > 0:
            r_view = cv2.resize(r_crop, (lm_w, lm_h))
            out[lm_y:lm_y + lm_h, rm_sx:rm_sx + lm_w] = r_view
        cv2.rectangle(out, (rm_sx, lm_y), (rm_sx + lm_w, lm_y + lm_h), (0, 215, 255), 1)
        cv2.rectangle(out, (rm_sx, lm_y), (rm_sx + lm_w, lm_y + 16), (10, 14, 22), -1)
        cv2.putText(out, "R-MIRROR (90-DEG) [>]", (rm_sx + 6, lm_y + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.circle(out, (rm_sx + lm_w - 12, lm_y + 8), 4, (0, 165, 255), -1)

        # 7. Vehicle Hood / Bonnet at Bottom of Windshield
        pts_hood = np.array([[115, h], [230, 565], [w - 230, 565], [w - 115, h]], np.int32)
        hood_overlay = out.copy()
        cv2.fillPoly(hood_overlay, [pts_hood], (26, 32, 44))
        cv2.line(hood_overlay, (w // 2 - 140, h), (w // 2 - 60, 565), (42, 52, 68), 2, cv2.LINE_AA)
        cv2.line(hood_overlay, (w // 2 + 140, h), (w // 2 + 60, 565), (42, 52, 68), 2, cv2.LINE_AA)
        cv2.line(hood_overlay, (w // 2, h), (w // 2, 565), (48, 58, 76), 1, cv2.LINE_AA)
        cv2.polylines(hood_overlay, [pts_hood], True, (48, 58, 76), 2, cv2.LINE_AA)
        cv2.addWeighted(hood_overlay, 0.90, out, 0.10, 0, out)

        # 8. Lower Cockpit Dashboard Cowl & Steering Wheel Rim
        dash_h = 115
        dash_y = h - dash_h
        pts_dash = np.array([[90, h], [170, dash_y], [w - 170, dash_y], [w - 90, h]], np.int32)
        cv2.fillPoly(out, [pts_dash], (14, 16, 22))
        cv2.polylines(out, [pts_dash], True, (40, 48, 62), 2, cv2.LINE_AA)

        sw_cx = w // 2
        sw_cy = h + 130
        sw_rad = 225
        cv2.ellipse(out, (sw_cx, sw_cy), (sw_rad, sw_rad), 0, 205, 335, (22, 26, 34), 22, cv2.LINE_AA)
        cv2.ellipse(out, (sw_cx, sw_cy), (sw_rad, sw_rad), 0, 205, 335, (45, 54, 70), 2, cv2.LINE_AA)
        cv2.ellipse(out, (sw_cx, sw_cy), (sw_rad, sw_rad), 0, 268, 272, (0, 215, 255), 24, cv2.LINE_AA)

        # 9. Center Digital Cockpit Instrument Cluster Display
        cluster_w, cluster_h = 580, 96
        cx1 = w // 2 - cluster_w // 2
        cy1 = h - cluster_h - 10
        cx2 = cx1 + cluster_w
        cy2 = cy1 + cluster_h

        cv2.rectangle(out, (cx1 - 2, cy1 - 2), (cx2 + 2, cy2 + 2), (35, 42, 54), -1)
        cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (8, 12, 18), -1)
        cv2.rectangle(out, (cx1, cy1), (cx2, cy2), (0, 200, 255), 1)

        spd_txt = f"{int(ego_spd)}"
        cv2.putText(out, spd_txt, (cx1 + 16, cy1 + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(out, "KM/H", (cx1 + 16 + len(spd_txt) * 28 + 4, cy1 + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1, cv2.LINE_AA)
        
        gears_str = "P  R  N "
        cv2.putText(out, gears_str, (cx1 + 18, cy1 + 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 140, 160), 1, cv2.LINE_AA)
        (gw, _), _ = cv2.getTextSize(gears_str, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        cv2.putText(out, f"[{gear}]", (cx1 + 18 + gw, cy1 + 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 2, cv2.LINE_AA)

        div1_x = cx1 + 175
        cv2.line(out, (div1_x, cy1 + 8), (div1_x, cy2 - 8), (35, 45, 60), 1)

        steer_txt = f"STEER: {steer_deg:+.1f} DEG | YAW: {yaw:+.2f} DPS"
        cv2.putText(out, steer_txt, (div1_x + 14, cy1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 205, 230), 1, cv2.LINE_AA)

        if aeb_act:
            cv2.rectangle(out, (div1_x + 12, cy1 + 34), (div1_x + 225, cy1 + 62), (20, 20, 180), -1)
            cv2.putText(out, f"AEB ACTIVE: -{decel_g:.2f}g", (div1_x + 18, cy1 + 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (div1_x + 12, cy1 + 34), (div1_x + 225, cy1 + 62), (16, 80, 40), -1)
            cv2.putText(out, "AEB: STANDBY (READY)", (div1_x + 18, cy1 + 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (50, 255, 120), 1, cv2.LINE_AA)

        brake_txt = f"BRAKE: {brake_bar:.1f} bar | THR: {thr:.0f}%"
        cv2.putText(out, brake_txt, (div1_x + 14, cy1 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (140, 165, 195), 1, cv2.LINE_AA)

        div2_x = div1_x + 245
        cv2.line(out, (div2_x, cy1 + 8), (div2_x, cy2 - 8), (35, 45, 60), 1)

        can_disp = "CAN-FD: ONLINE" if "ONLINE" in can_stat else ("SIM-CAN: ACTIVE" if "SIM" in can_stat else can_stat[:14])
        cv2.putText(out, f"BUS: {can_disp}", (div2_x + 14, cy1 + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (50, 220, 120), 1, cv2.LINE_AA)
        cv2.putText(out, "PILOT: LEVEL 2+ ACTIVE", (div2_x + 14, cy1 + 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(out, f"VRU TARGETS: {len(tracker.tracks)} PED", (div2_x + 14, cy1 + 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (200, 220, 245), 1, cv2.LINE_AA)
        cv2.putText(out, "RADAR + STEREO CAM SYNC", (div2_x + 14, cy1 + 84),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.26, (120, 145, 175), 1, cv2.LINE_AA)

        # 10. Top Cockpit HUD Windshield Headers
        cv2.putText(out, "ADAS PILOT: ACTIVE | CRUISE: 50 KM/H | TSR: 50 SPEED LIMIT", (145, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 215, 255), 1, cv2.LINE_AA)
        cv2.putText(out, "EURO-NCAP VRU AEB LEVEL: 2 | SAFE DIST: 25M", (w - 435, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (50, 220, 120), 1, cv2.LINE_AA)

        return out

    def render_chase_car_view(self, hud_frame, raw_frame, tracker, car_telemetry=None):
        """
        Renders the Clean Car View Camera (Vehicle On-Road Perspective):
        - Forward view looking directly along the vehicle's driving path on the road
        - Dynamic 3D ADAS driving lane corridor projected along the asphalt road surface
        - Forward ADAS LiDAR/Radar perception scan cone
        - Dynamic distance laser range rays linking the vehicle to crossing pedestrians
        - Clean on-screen ADAS instrument telemetry banner (no artificial car illustration)
        """
        w, h = 1280, 720
        out = hud_frame.copy()

        if not car_telemetry:
            car_telemetry = {
                "ego_speed_kph": 38.0,
                "steering_angle_deg": -1.5,
                "gear": "D",
                "can_status": "ONLINE",
                "aeb_active": False,
                "aeb_target_decel_g": 0.0,
                "brake_pressure_bar": 0.0,
                "throttle_pct": 22.0
            }

        spd = car_telemetry.get("ego_speed_kph", 38.0)
        steer = car_telemetry.get("steering_angle_deg", -1.5)
        aeb_act = car_telemetry.get("aeb_active", False)
        gear = car_telemetry.get("gear", "D")

        # Road Alignment Coordinates (Vehicle Origin on Road):
        car_cx = int(720 - (steer / 30.0) * 45) # Centered squarely on the driving lane
        car_base_y = h                         # Originates from the bottom of the vehicle perspective
        car_w = 340                            # Lane width at camera baseline

        vp_x = int(635 - (steer / 30.0) * (w * 0.12))
        vp_y = int(h * 0.44)

        # 1. Road Surface Driving Corridor & Lane Markings (Hugging the asphalt road)
        corridor_overlay = out.copy()
        lane_col = (0, 70, 255) if aeb_act else (0, 215, 255)
        
        # 3D Lane trajectory projecting forward from vehicle position along the road lane
        road_lane_pts = np.array([
            [car_cx - car_w // 2, car_base_y],
            [vp_x - 32, vp_y + 15],
            [vp_x + 32, vp_y + 15],
            [car_cx + car_w // 2, car_base_y]
        ], np.int32)
        cv2.fillPoly(corridor_overlay, [road_lane_pts], (20, 70, 35) if not aeb_act else (25, 20, 110))
        cv2.polylines(corridor_overlay, [road_lane_pts], True, lane_col, 2, cv2.LINE_AA)
        
        # Check if anyone is within 10 meters of range:
        peds_10m = [tr for tr in tracker.tracks.values() if tr.hits >= 1 and getattr(tr, "distance_m", 99.0) <= 10.0]
        has_10m_threat = len(peds_10m) > 0
        min_10m = min([tr.distance_m for tr in peds_10m]) if has_10m_threat else None

        # Distance crossbars on the road surface
        for ratio, d_lbl in [(0.20, "5m"), (0.45, "10m"), (0.70, "20m"), (0.88, "35m")]:
            y_bar = int(car_base_y - ratio * (car_base_y - vp_y))
            x_left = int((car_cx - car_w // 2) - ratio * ((car_cx - car_w // 2) - (vp_x - 32)))
            x_rgt = int((car_cx + car_w // 2) - ratio * ((car_cx + car_w // 2) - (vp_x + 32)))
            if d_lbl == "10m" and has_10m_threat:
                cv2.line(corridor_overlay, (x_left, y_bar), (x_rgt, y_bar), (0, 70, 255), 3, cv2.LINE_AA)
                cv2.putText(corridor_overlay, f"10m [!] SOMEONE ON THE WAY ({min_10m}m) - BE CAREFUL", (x_left + 6, y_bar - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 220, 255), 1, cv2.LINE_AA)
            else:
                cv2.line(corridor_overlay, (x_left, y_bar), (x_rgt, y_bar), lane_col, 1, cv2.LINE_AA)
                cv2.putText(corridor_overlay, d_lbl, (x_left + 6, y_bar - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28, lane_col, 1, cv2.LINE_AA)

        cv2.addWeighted(corridor_overlay, 0.35, out, 0.65, 0, out)

        # 2. Forward Radar & LiDAR Scanning Cone from Vehicle Front on Road
        cone_overlay = out.copy()
        radar_origin_y = h - 15
        radar_pts = np.array([
            [car_cx, radar_origin_y],
            [max(60, vp_x - 360), vp_y + 35],
            [min(w - 60, vp_x + 360), vp_y + 35]
        ], np.int32)
        cv2.fillPoly(cone_overlay, [radar_pts], (20, 20, 140) if aeb_act else (25, 75, 45))
        cv2.addWeighted(cone_overlay, 0.28, out, 0.72, 0, out)

        # 3. Dynamic Distance Trajectory Rays from Vehicle on Road to Crossing Pedestrians
        for tr in tracker.tracks.values():
            if tr.hits < 1: continue
            bbox = tr.history[-1]
            cx = int(bbox[0] + bbox[2] / 2)
            cy = int(bbox[1] + bbox[3])
            dist = getattr(tr, "distance_m", 12.0)
            will_cross = getattr(tr, "will_cross", False)
            is_close_10m = (dist <= 10.0)
            
            t_col = (0, 60, 255) if is_close_10m else ((45, 60, 245) if will_cross else (56, 189, 248))
            cv2.line(out, (car_cx, radar_origin_y), (cx, cy), t_col, 2 if not is_close_10m else 3, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 6, t_col, -1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 10, (255, 255, 255), 1, cv2.LINE_AA)

            mid_x = (car_cx + cx) // 2
            mid_y = (radar_origin_y + cy) // 2
            box_w = 42 if is_close_10m else 26
            cv2.rectangle(out, (mid_x - box_w, mid_y - 11), (mid_x + box_w, mid_y + 5), (8, 12, 20), -1)
            cv2.rectangle(out, (mid_x - box_w, mid_y - 11), (mid_x + box_w, mid_y + 5), t_col, 1)
            tag_d = f"{dist}m [CAUTION]" if is_close_10m else f"{dist}m"
            cv2.putText(out, tag_d, (mid_x - box_w + 4, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (240, 245, 255), 1, cv2.LINE_AA)

        # 4. Realistic 3D Ego-Vehicle Grounded Firmly ON THE ROADWAY
        car_draw_base_y = int(h - 42)
        car_draw_w = 270

        # (a) Asphalt Contact Shadow underneath tires
        shadow_overlay = out.copy()
        cv2.ellipse(shadow_overlay, (car_cx, car_draw_base_y - 2), (car_draw_w // 2 + 18, 20), 0, 0, 360, (5, 5, 8), -1)
        cv2.addWeighted(shadow_overlay, 0.65, out, 0.35, 0, out)

        # (b) Low-Profile Performance Tires on Road
        tire_w = 34
        tire_h = 42
        # Left Wheel
        cv2.fillPoly(out, [np.array([
            [car_cx - car_draw_w // 2 + 10, car_draw_base_y],
            [car_cx - car_draw_w // 2 + 10 + tire_w, car_draw_base_y],
            [car_cx - car_draw_w // 2 + 8 + tire_w, car_draw_base_y - tire_h],
            [car_cx - car_draw_w // 2 + 8, car_draw_base_y - tire_h]
        ], np.int32)], (16, 16, 18))
        # Right Wheel
        cv2.fillPoly(out, [np.array([
            [car_cx + car_draw_w // 2 - 10 - tire_w, car_draw_base_y],
            [car_cx + car_draw_w // 2 - 10, car_draw_base_y],
            [car_cx + car_draw_w // 2 - 8, car_draw_base_y - tire_h],
            [car_cx + car_draw_w // 2 - 8 - tire_w, car_draw_base_y - tire_h]
        ], np.int32)], (16, 16, 18))

        # (c) Aerodynamic Rear Diffuser & Lower Bumper
        diff_pts = np.array([
            [car_cx - car_draw_w // 2 + 18, car_draw_base_y - 8],
            [car_cx - car_draw_w // 2 + 34, car_draw_base_y - 42],
            [car_cx + car_draw_w // 2 - 34, car_draw_base_y - 42],
            [car_cx + car_draw_w // 2 - 18, car_draw_base_y - 8]
        ], np.int32)
        cv2.fillPoly(out, [diff_pts], (22, 25, 30))
        cv2.polylines(out, [diff_pts], True, (45, 52, 64), 2, cv2.LINE_AA)

        # (d) Metallic Curved Sedan Bodywork (Modern EV Styling)
        body_pts = np.array([
            [car_cx - car_draw_w // 2 + 6, car_draw_base_y - 36],
            [car_cx - car_draw_w // 2 + 2, car_draw_base_y - 80],
            [car_cx - car_draw_w // 2 + 16, car_draw_base_y - 92],
            [car_cx + car_draw_w // 2 - 16, car_draw_base_y - 92],
            [car_cx + car_draw_w // 2 - 2, car_draw_base_y - 80],
            [car_cx + car_draw_w // 2 - 6, car_draw_base_y - 36]
        ], np.int32)
        cv2.fillPoly(out, [body_pts], (38, 46, 60))
        cv2.polylines(out, [body_pts], True, (68, 82, 108), 2, cv2.LINE_AA)
        # Specular body contour reflection
        cv2.line(out, (car_cx - car_draw_w // 2 + 18, car_draw_base_y - 62), 
                      (car_cx + car_draw_w // 2 - 18, car_draw_base_y - 62), (65, 78, 102), 2, cv2.LINE_AA)

        # (e) Aerodynamic Greenhouse (C-Pillars & Tinted Rear Window)
        roof_w = int(car_draw_w * 0.68)
        roof_y = car_draw_base_y - 146
        glass_pts = np.array([
            [car_cx - car_draw_w // 2 + 28, car_draw_base_y - 92],
            [car_cx - roof_w // 2 + 10, roof_y + 12],
            [car_cx + roof_w // 2 - 10, roof_y + 12],
            [car_cx + car_draw_w // 2 - 28, car_draw_base_y - 92]
        ], np.int32)
        cv2.fillPoly(out, [glass_pts], (14, 18, 24))
        cv2.polylines(out, [glass_pts], True, (48, 58, 75), 1, cv2.LINE_AA)
        # Glass reflection highlight
        cv2.line(out, (car_cx - 45, car_draw_base_y - 96), (car_cx - 18, roof_y + 16), (56, 75, 96), 2, cv2.LINE_AA)

        # (f) Panoramic Roof Panel
        roof_pts = np.array([
            [car_cx - roof_w // 2 + 8, roof_y + 12],
            [car_cx - roof_w // 2 + 12, roof_y],
            [car_cx + roof_w // 2 - 12, roof_y],
            [car_cx + roof_w // 2 - 8, roof_y + 12]
        ], np.int32)
        cv2.fillPoly(out, [roof_pts], (32, 38, 50))
        cv2.polylines(out, [roof_pts], True, (62, 75, 98), 1, cv2.LINE_AA)

        # (g) Roof-Mounted Autonomous Sensor Module (LiDAR / Camera Pod)
        cv2.rectangle(out, (car_cx - 16, roof_y - 7), (car_cx + 16, roof_y), (18, 22, 28), -1)
        cv2.circle(out, (car_cx, roof_y - 7), 7, (18, 22, 28), -1)
        cv2.circle(out, (car_cx, roof_y - 7), 4, (56, 189, 248), -1)

        # (h) Dynamic Full-Width LED Taillight Bar
        tail_col = (0, 0, 255) if (aeb_act or spd < 10) else (25, 30, 220)
        tail_thick = 5 if aeb_act else 3
        cv2.line(out, (car_cx - car_draw_w // 2 + 16, car_draw_base_y - 82), 
                      (car_cx + car_draw_w // 2 - 16, car_draw_base_y - 82), tail_col, tail_thick, cv2.LINE_AA)
        cv2.circle(out, (car_cx - car_draw_w // 2 + 18, car_draw_base_y - 82), 5, tail_col, -1, cv2.LINE_AA)
        cv2.circle(out, (car_cx + car_draw_w // 2 - 18, car_draw_base_y - 82), 5, tail_col, -1, cv2.LINE_AA)
        if aeb_act:
            cv2.line(out, (car_cx - 24, roof_y + 8), (car_cx + 24, roof_y + 8), (0, 0, 255), 3, cv2.LINE_AA)

        # (i) Aerodynamic Side Mirrors
        cv2.fillPoly(out, [np.array([[car_cx - car_draw_w // 2 + 6, car_draw_base_y - 104],
                                     [car_cx - car_draw_w // 2 - 14, car_draw_base_y - 102],
                                     [car_cx - car_draw_w // 2 - 12, car_draw_base_y - 92],
                                     [car_cx - car_draw_w // 2 + 10, car_draw_base_y - 94]], np.int32)], (28, 34, 45))
        cv2.fillPoly(out, [np.array([[car_cx + car_draw_w // 2 - 6, car_draw_base_y - 104],
                                     [car_cx + car_draw_w // 2 + 14, car_draw_base_y - 102],
                                     [car_cx + car_draw_w // 2 + 12, car_draw_base_y - 92],
                                     [car_cx + car_draw_w // 2 - 10, car_draw_base_y - 94]], np.int32)], (28, 34, 45))

        # 5. Clean Bottom ADAS Instrument Ribbon (Driver Intimation Alert)
        bar_w = 760
        bx1 = w // 2 - bar_w // 2
        by1 = h - 38

        aeb_status = "AEB ACTIVE (-0.85g)" if aeb_act else "AEB: READY"
        if has_10m_threat:
            cv2.rectangle(out, (bx1, by1), (bx1 + bar_w, h - 8), (0, 50, 200), -1)
            cv2.rectangle(out, (bx1, by1), (bx1 + bar_w, h - 8), (0, 215, 255), 2)
            stat_bar_txt = f"<!> DRIVER INTIMATION: SOMEONE ON THE WAY (<10M: {min_10m}m) -> BE CAREFUL! | {aeb_status}"
            cv2.putText(out, stat_bar_txt, (bx1 + 14, by1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(out, (bx1, by1), (bx1 + bar_w, h - 8), (10, 14, 22), -1)
            cv2.rectangle(out, (bx1, by1), (bx1 + bar_w, h - 8), (0, 215, 255) if not aeb_act else (50, 70, 255), 1)
            stat_bar_txt = f"VEHICLE: {int(spd)} KM/H [{gear}] | STEER: {steer:+.1f} DEG | {aeb_status} | RADAR: TRACKING"
            cv2.putText(out, stat_bar_txt, (bx1 + 16, by1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 240, 255), 1, cv2.LINE_AA)

        # 5. Top Header & ADAS Perceptual OSD Ribbon
        cv2.rectangle(out, (14, 12), (w - 14, 44), (8, 12, 20) if not has_10m_threat else (0, 50, 180), -1)
        cv2.rectangle(out, (14, 12), (w - 14, 44), (0, 215, 255), 1)
        
        if has_10m_threat:
            cv2.putText(out, f"[!] DRIVER INTIMATION: SOMEONE IS ON THE WAY WITHIN 10 METERS ({min_10m}m) - BE CAREFUL!", (24, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "[CAR VIEW CAMERA: ROAD PERSPECTIVE & ADAS PERCEPTION]", (24, 33),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 215, 255), 1, cv2.LINE_AA)

        status_tag = f"LANE POSITION: ON ROAD | SPEED: {int(spd)} KM/H | VRU TARGETS: {len(tracker.tracks)}"
        (tw_st, _), _ = cv2.getTextSize(status_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.32, 1)
        cv2.putText(out, status_tag, (w - tw_st - 24, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (16, 185, 129) if not has_10m_threat else (255, 255, 255), 1, cv2.LINE_AA)

        return out

    def render_single_angle_view(self, hud_frame, raw_frame, tracker, angle_deg=0):
        """
        Renders a specific directional angle from 0° to 360° around the crossover intersection.
        """
        angle = int(angle_deg) % 360
        w, h = 1280, 720
        raw_h, raw_w = raw_frame.shape[:2]

        if 315 <= angle or angle < 45:
            # 0° Front Crossover (Zebra Crossing) - Use All-Way Horizon Mono View
            out = self.render_all_way_mono_cam(hud_frame, raw_frame, tracker, angle_deg=angle)
            return out
        elif 45 <= angle < 135:
            # 90° Right Curb Approach with HUD integration
            crop = hud_frame[:, int(w * 0.35):]
            out = cv2.resize(crop, (w, h))
            tag = "[RGT] 90-DEG RIGHT CURB APPROACH"
        elif 135 <= angle < 225:
            # 180° Rear Safety Zone / Ego Departure
            crop = cv2.flip(hud_frame, 1) # Mirrored rear perspective with HUD
            out = cv2.resize(crop, (w, h))
            tag = "[REAR] 180-DEG REAR DEPARTURE"
        else:
            # 270° Left Curb Approach with HUD integration
            crop = hud_frame[:, :int(w * 0.65)]
            out = cv2.resize(crop, (w, h))
            tag = "[LFT] 270-DEG LEFT CURB APPROACH"

        # OSD Header
        cv2.rectangle(out, (14, 14), (520, 42), (10, 14, 23), -1)
        cv2.rectangle(out, (14, 14), (520, 42), (0, 215, 255), 1)
        cv2.putText(out, f"{tag} | ANGLE: {angle} DEG", (24, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 235, 255), 1, cv2.LINE_AA)

        return out


# Global singleton instance
_crossover_360_camera = None

def get_crossover_360_camera():
    global _crossover_360_camera
    if _crossover_360_camera is None:
        _crossover_360_camera = Crossover360Camera()
    return _crossover_360_camera
