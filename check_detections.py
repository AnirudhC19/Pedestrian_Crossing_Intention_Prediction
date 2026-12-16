import cv2
from live_tracker import LivePedestrianTracker

tracker = LivePedestrianTracker()
cap = cv2.VideoCapture('dashboard/pedestrian_test_video.mp4')

frame_idx = 0
detected_frames = 0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1
    # detect on every frame
    dets = tracker.detect_pedestrians(frame)
    if len(dets) > 0:
        detected_frames += 1
        if detected_frames <= 10:
            print(f"Frame {frame_idx}: {len(dets)} detections -> {dets}")

cap.release()
print(f"Total frames: {total_frames}, Frames with detections: {detected_frames} ({detected_frames/total_frames*100:.1f}%)")
