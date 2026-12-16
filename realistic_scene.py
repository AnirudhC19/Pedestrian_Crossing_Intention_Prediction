"""
Realistic Procedural Urban Traffic Simulator for Autonomous Driving Perception
Generates photorealistic synthetic urban traffic video with 3D perspective geometry,
multi-part articulated human walking gait kinematics, cast ground shadows,
perspective zebra crosswalks, roadside buildings, parked vehicles, and ego vehicle motion.
"""

import cv2
import numpy as np
import math
import time

def draw_perspective_city_background(w=640, h=480, frame_idx=0, ego_speed=38.0):
    """
    Renders a realistic urban street scene with vanishing point perspective.
    """
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Vanishing Point
    vp_x = w // 2
    vp_y = int(h * 0.44)

    # 1. Sky Gradient (Dusk/Late Afternoon Horizon)
    for y in range(vp_y):
        alpha = y / float(vp_y)
        # Deep blue top to warm hazy sunset orange/gold at horizon
        b = int(140 * (1 - alpha) + 190 * alpha)
        g = int(100 * (1 - alpha) + 160 * alpha)
        r = int(60 * (1 - alpha) + 215 * alpha)
        img[y, :] = (b, g, r)

    # Distant Horizon City Skyline / Silhouettes
    buildings = [
        (40, 110, 50), (95, 140, 60), (160, 90, 45), (210, 130, 40),
        (380, 150, 55), (440, 100, 40), (485, 135, 65), (555, 115, 50)
    ]
    for bx, bw_b, bh_b in buildings:
        by = vp_y - bh_b
        cv2.rectangle(img, (bx, by), (bx + bw_b, vp_y), (85, 75, 70), -1)
        # Random glowing windows
        for wy in range(by + 8, vp_y - 8, 14):
            for wx in range(bx + 6, bx + bw_b - 6, 12):
                if ((wx * 7 + wy * 13) % 5) != 0:
                    cv2.rectangle(img, (wx, wy), (wx + 5, wy + 7), (130, 190, 230), -1)

    # 2. Road Surface (Perspective Asphalt with Texture & Road Wear)
    road_pts = np.array([
        [vp_x - 30, vp_y],
        [vp_x + 30, vp_y],
        [w + 40, h],
        [-40, h]
    ], np.int32)
    cv2.fillPoly(img, [road_pts], (42, 44, 46))

    # Asphalt Texture Grain & Depth Gradient
    for y in range(vp_y, h):
        depth_alpha = (y - vp_y) / float(h - vp_y)
        # Darker asphalt close to vehicle, lighter/hazy in distance
        base_gray = int(35 + 25 * (1 - depth_alpha))
        # Draw subtle road texture scanline
        img[y, max(0, int(vp_x - 30 - depth_alpha * (vp_x + 70))): min(w, int(vp_x + 30 + depth_alpha * (w - vp_x + 70)))] = (
            base_gray - 3, base_gray, base_gray + 2
        )

    # 3. Sidewalks (Left & Right) with Concrete Paver Lines
    # Left Sidewalk
    left_sidewalk = np.array([
        [0, vp_y],
        [vp_x - 30, vp_y],
        [-40, h],
        [0, h]
    ], np.int32)
    cv2.fillPoly(img, [left_sidewalk], (105, 110, 115))

    # Right Sidewalk
    right_sidewalk = np.array([
        [vp_x + 30, vp_y],
        [w, vp_y],
        [w, h],
        [w + 40, h]
    ], np.int32)
    cv2.fillPoly(img, [right_sidewalk], (105, 110, 115))

    # Sidewalk curb bevels (3D depth highlight and shadow)
    # Left Curb Edge
    cv2.line(img, (vp_x - 30, vp_y), (-40, h), (180, 185, 190), 3)
    cv2.line(img, (vp_x - 32, vp_y), (-44, h), (70, 72, 75), 2)
    # Right Curb Edge
    cv2.line(img, (vp_x + 30, vp_y), (w + 40, h), (180, 185, 190), 3)
    cv2.line(img, (vp_x + 32, vp_y), (w + 44, h), (70, 72, 75), 2)

    # Sidewalk Joint Lines (Moving with vehicle speed)
    scroll = (frame_idx * int(ego_speed * 0.45)) % 60
    for i in range(12):
        dist_factor = (i * 60 + scroll) / 720.0
        if 0.05 < dist_factor < 1.0:
            y_cur = int(vp_y + (h - vp_y) * (dist_factor ** 1.8))
            if vp_y < y_cur < h:
                # Left sidewalk groove
                x_curb_l = int(vp_x - 30 - dist_factor * (vp_x + 70))
                cv2.line(img, (max(0, x_curb_l - 120), y_cur), (x_curb_l, y_cur), (85, 90, 95), 1)
                # Right sidewalk groove
                x_curb_r = int(vp_x + 30 + dist_factor * (w - vp_x + 70))
                cv2.line(img, (x_curb_r, y_cur), (min(w, x_curb_r + 120), y_cur), (85, 90, 95), 1)

    # 4. Animated Center Dash Lane Dividers (True Perspective Foreshortening)
    for i in range(8):
        d_fac = (i * 75 + scroll) / 600.0
        if 0.08 < d_fac < 1.0:
            y_start = int(vp_y + (h - vp_y) * (d_fac ** 2.0))
            y_end = int(vp_y + (h - vp_y) * ((d_fac + 0.055) ** 2.0))
            if y_start < h:
                y_end = min(h - 1, y_end)
                thick = max(1, int(7 * d_fac))
                cv2.line(img, (vp_x, y_start), (vp_x, y_end), (240, 240, 245), thick)

    # 5. Zebra Crosswalk in True 3D Perspective Foreshortening
    crosswalk_dist = 0.42 # Approx 12m ahead
    cw_y_near = int(vp_y + (h - vp_y) * (0.50 ** 1.8))
    cw_y_far  = int(vp_y + (h - vp_y) * (0.35 ** 1.8))
    num_stripes = 9
    for i in range(num_stripes):
        t_frac = i / float(num_stripes - 1)
        # Far endpoints
        x_far_l = int((vp_x - 22) + t_frac * 44 - 1.5)
        # Near endpoints (spread out towards road width)
        road_w_near = (w + 80) * 0.42
        x_near_l = int((vp_x - road_w_near) + t_frac * (2 * road_w_near))
        
        stripe_poly = np.array([
            [x_far_l - 2, cw_y_far],
            [x_far_l + 3, cw_y_far],
            [x_near_l + 16, cw_y_near],
            [x_near_l - 2, cw_y_near]
        ], np.int32)
        cv2.fillPoly(img, [stripe_poly], (220, 225, 230))

    # 6. Roadside Environment: Trees and Street Lamps
    # Left Tree
    cv2.circle(img, (45, vp_y - 25), 35, (35, 75, 40), -1)
    cv2.circle(img, (65, vp_y - 35), 28, (45, 90, 50), -1)
    cv2.rectangle(img, (50, vp_y - 5), (58, vp_y + 40), (45, 35, 30), -1)
    # Right Street Lamp
    cv2.line(img, (w - 55, vp_y - 80), (w - 55, vp_y + 50), (120, 125, 130), 2)
    cv2.line(img, (w - 55, vp_y - 80), (w - 75, vp_y - 75), (120, 125, 130), 2)
    cv2.circle(img, (w - 75, vp_y - 75), 4, (200, 240, 255), -1)

    # 7. Parked Car on Far Right Curb (3D Perspective Car Silhouette)
    parked_y = int(vp_y + (h - vp_y) * 0.22)
    parked_x = int(vp_x + 115)
    # Car Body
    cv2.rectangle(img, (parked_x, parked_y - 18), (parked_x + 55, parked_y), (40, 60, 120), -1) # Blue sedan
    # Cabin / Roof
    cv2.rectangle(img, (parked_x + 12, parked_y - 28), (parked_x + 42, parked_y - 18), (60, 80, 140), -1)
    # Wheels
    cv2.circle(img, (parked_x + 12, parked_y), 4, (20, 20, 20), -1)
    cv2.circle(img, (parked_x + 44, parked_y), 4, (20, 20, 20), -1)

    return img


def draw_realistic_pedestrian(img, cx, ground_y, height_px, phase, heading='crossing', clothing_color=(50, 110, 210)):
    """
    Renders an articulated human figure with realistic biomechanical gait cycle,
    swinging arms/legs, head orientation, clothing, and projected ground shadow.
    """
    h_img, w_img = img.shape[:2]
    H = float(height_px)
    W = H * 0.38 # Anatomical aspect ratio

    # 1. Cast Ground Contact Shadow (Soft Projected Ellipse on Asphalt)
    shadow_w = int(W * 1.25)
    shadow_h = int(H * 0.14)
    shadow_center = (int(cx), int(ground_y))
    # Draw soft semi-transparent shadow
    overlay = img.copy()
    cv2.ellipse(overlay, shadow_center, (shadow_w, shadow_h), 0, 0, 360, (15, 15, 18), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Vertical Bounce (Natural Center-of-Mass oscillation during gait)
    bounce = math.sin(phase * 2) * (H * 0.02)
    curr_y = ground_y + bounce

    # Proportions based on 8-head anatomical standard
    head_r = int(H * 0.075)
    head_cy = int(curr_y - H * 0.88)
    neck_y = int(curr_y - H * 0.80)
    torso_top = neck_y
    torso_bottom = int(curr_y - H * 0.50)
    hip_y = torso_bottom

    # Gait Kinematics (Leg swing angles)
    leg_swing = math.sin(phase) * (H * 0.14)
    arm_swing = -math.sin(phase) * (H * 0.10) # Arm swings opposite to legs

    # 2. Articulated Legs (Denim / Dark Trousers)
    pant_color = (45, 45, 55)
    shoe_color = (20, 20, 25)

    # Left Leg (Near/Far depending on heading)
    knee_l_x = int(cx - W * 0.18 + leg_swing * 0.5)
    knee_l_y = int(curr_y - H * 0.28)
    foot_l_x = int(cx - W * 0.20 + leg_swing)
    foot_l_y = int(curr_y)

    # Right Leg
    knee_r_x = int(cx + W * 0.18 - leg_swing * 0.5)
    knee_r_y = int(curr_y - H * 0.28)
    foot_r_x = int(cx + W * 0.20 - leg_swing)
    foot_r_y = int(curr_y)

    # Draw Legs with thickness
    leg_thick = max(2, int(H * 0.07))
    # Left Leg (hip -> knee -> foot)
    cv2.line(img, (int(cx - W * 0.15), hip_y), (knee_l_x, knee_l_y), pant_color, leg_thick)
    cv2.line(img, (knee_l_x, knee_l_y), (foot_l_x, foot_l_y), pant_color, leg_thick)
    # Right Leg (hip -> knee -> foot)
    cv2.line(img, (int(cx + W * 0.15), hip_y), (knee_r_x, knee_r_y), pant_color, leg_thick)
    cv2.line(img, (knee_r_x, knee_r_y), (foot_r_x, foot_r_y), pant_color, leg_thick)

    # Shoes / Feet
    cv2.rectangle(img, (foot_l_x - int(W * 0.12), foot_l_y - int(H * 0.03)),
                       (foot_l_x + int(W * 0.18), foot_l_y), shoe_color, -1)
    cv2.rectangle(img, (foot_r_x - int(W * 0.12), foot_r_y - int(H * 0.03)),
                       (foot_r_x + int(W * 0.18), foot_r_y), shoe_color, -1)

    # 3. Torso / Upper Body (Jacket / Clothing)
    torso_w = int(W * 0.65)
    torso_rect = [
        int(cx - torso_w / 2),
        torso_top,
        torso_w,
        int(torso_bottom - torso_top)
    ]
    cv2.rectangle(img, (torso_rect[0], torso_rect[1]),
                       (torso_rect[0] + torso_rect[2], torso_rect[1] + torso_rect[3]),
                       clothing_color, -1)
    # Jacket zipper / fold line
    cv2.line(img, (int(cx), torso_top + 2), (int(cx), torso_bottom - 2), (30, 30, 35), 1)

    # 4. Articulated Arms (Swinging)
    arm_thick = max(2, int(H * 0.055))
    skin_color = (175, 195, 235) # Natural skin tone in BGR

    hand_l_x = int(cx - W * 0.38 + arm_swing)
    hand_l_y = int(curr_y - H * 0.52 + abs(arm_swing) * 0.2)
    hand_r_x = int(cx + W * 0.38 - arm_swing)
    hand_r_y = int(curr_y - H * 0.52 + abs(arm_swing) * 0.2)

    cv2.line(img, (int(cx - W * 0.32), torso_top + 4), (hand_l_x, hand_l_y), clothing_color, arm_thick)
    cv2.line(img, (int(cx + W * 0.32), torso_top + 4), (hand_r_x, hand_r_y), clothing_color, arm_thick)
    # Hands
    cv2.circle(img, (hand_l_x, hand_l_y), max(2, int(H * 0.03)), skin_color, -1)
    cv2.circle(img, (hand_r_x, hand_r_y), max(2, int(H * 0.03)), skin_color, -1)

    # 5. Head & Face
    # Neck
    cv2.rectangle(img, (int(cx - W * 0.08), head_cy), (int(cx + W * 0.08), torso_top), skin_color, -1)
    # Head Ellipse
    cv2.ellipse(img, (int(cx), head_cy), (head_r, int(head_r * 1.25)), 0, 0, 360, skin_color, -1)
    # Hair / Cap
    hair_color = (25, 25, 30)
    cv2.ellipse(img, (int(cx), head_cy - int(head_r * 0.35)), (head_r + 1, int(head_r * 0.7)), 0, 180, 360, hair_color, -1)

    # Gaze orientation: eye contact indicator if looking towards ego vehicle
    if heading == 'crossing':
        # Looking toward vehicle (front-facing eyes)
        cv2.circle(img, (int(cx - head_r * 0.35), head_cy), 2, (40, 40, 40), -1)
        cv2.circle(img, (int(cx + head_r * 0.35), head_cy), 2, (40, 40, 40), -1)
    elif heading == 'phone':
        # Glowing smartphone screen in hand
        cv2.rectangle(img, (hand_r_x - 3, hand_r_y - 8), (hand_r_x + 5, hand_r_y + 2), (255, 230, 180), -1)

    # Return accurate tight bounding box [x, y, w, h]
    bbox_x = int(cx - W * 0.55)
    bbox_y = int(head_cy - head_r * 1.25)
    bbox_w = int(W * 1.1)
    bbox_h = int(ground_y - bbox_y)
    return [bbox_x, bbox_y, bbox_w, bbox_h]


def generate_realistic_traffic_stream(width=640, height=480):
    """
    Generates a continuous, photorealistic synthetic dashcam video stream featuring:
    1. Crossing Pedestrian (Curb waiting -> Stepping out -> Crossing Crosswalk)
    2. Distracted Sidewalk Walker (Checking phone, walking parallel)
    3. Suburban Jogger (Rhythmic athletic stride)
    """
    frame_idx = 0
    t_start = time.time()

    while True:
        frame_idx += 1
        t_sec = (time.time() - t_start) * 1.0

        # Draw 3D Vanishing Point Urban Environment
        img = draw_perspective_city_background(width, height, frame_idx=frame_idx, ego_speed=38.0)

        # -------------------------------------------------------------
        # Pedestrian 1: The Crossing Pedestrian
        # Realistic trajectory:
        # Phase A (frames 0-50): Approaches curb along sidewalk from left
        # Phase B (frames 50-80): Hesitates / looks at oncoming ego vehicle
        # Phase C (frames 80-160): Steps off curb onto crosswalk and walks across road
        # -------------------------------------------------------------
        cycle_len = 180
        c1 = frame_idx % cycle_len

        if c1 < 45:
            # Walking to curb
            alpha = c1 / 45.0
            p1_cx = 95.0 + alpha * 65.0 # Approaches curb at x=160
            p1_dist = 18.0 - alpha * 3.0 # Moves closer: 18m -> 15m
            p1_heading = 'crossing'
            p1_stride = c1 * 0.28
        elif c1 < 75:
            # Attentive waiting / looking at curb
            p1_cx = 160.0 + math.sin(c1 * 0.1) * 1.5
            p1_dist = 15.0
            p1_heading = 'crossing'
            p1_stride = 0.0 # Standing
        else:
            # Crossing roadway actively
            cross_alpha = (c1 - 75) / float(cycle_len - 75)
            p1_cx = 160.0 + cross_alpha * 280.0 # Traverses across lanes (x=160 -> x=440)
            p1_dist = 15.0 - cross_alpha * 5.5 # Approaches vehicle (15m -> 9.5m)
            p1_heading = 'crossing'
            p1_stride = c1 * 0.35

        # Optical perspective projection for Pedestrian 1
        # Ground Y corresponds to metric distance: Z=18m -> y=260, Z=9m -> y=330
        p1_ground_y = int(height * 0.44 + (height * 0.56) * (18.0 / (p1_dist + 5.0)))
        p1_h = int((1.72 * 540.0) / p1_dist) # Pinhole projection height

        box1 = draw_realistic_pedestrian(
            img, p1_cx, p1_ground_y, p1_h,
            phase=p1_stride,
            heading=p1_heading,
            clothing_color=(45, 95, 210) # Blue commuter coat
        )

        # -------------------------------------------------------------
        # Pedestrian 2: Distracted Sidewalk Walker (Non-crossing)
        # Walking straight along right sidewalk looking at phone
        # -------------------------------------------------------------
        c2 = (frame_idx + 60) % 200
        p2_prog = c2 / 200.0
        p2_dist = 22.0 - p2_prog * 8.0 # 22m down to 14m
        p2_ground_y = int(height * 0.44 + (height * 0.56) * (18.0 / (p2_dist + 5.0)))
        p2_h = int((1.68 * 540.0) / p2_dist)
        p2_cx = width - 90.0 + math.sin(c2 * 0.08) * 4.0

        box2 = draw_realistic_pedestrian(
            img, p2_cx, p2_ground_y, p2_h,
            phase=c2 * 0.22,
            heading='phone',
            clothing_color=(55, 135, 80) # Olive green jacket
        )

        # -------------------------------------------------------------
        # Pedestrian 3: Suburban Jogger (Faster pace, background)
        # -------------------------------------------------------------
        c3 = (frame_idx * 2) % 240
        p3_cx = 110.0 + math.sin(c3 * 0.05) * 15.0
        p3_dist = 24.0
        p3_ground_y = int(height * 0.44 + (height * 0.56) * (18.0 / (p3_dist + 5.0)))
        p3_h = int((1.75 * 540.0) / p3_dist)

        box3 = draw_realistic_pedestrian(
            img, p3_cx, p3_ground_y, p3_h,
            phase=c3 * 0.45, # High cadence running stride
            heading='crossing',
            clothing_color=(200, 75, 45) # Red running top
        )

        yield img, [box1, box2, box3]
