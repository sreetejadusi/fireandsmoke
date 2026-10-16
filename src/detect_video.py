import cv2
import numpy as np
import onnxruntime as ort
import time
import csv
import os
import argparse
from collections import deque
from datetime import datetime

# ==========================================
# ⚙️ CONFIGURATION & HYPERPARAMETERS
# ==========================================
MODEL_PATH = "model/best.onnx"
VIDEO_PATH = "video/testing.mp4"
LOG_DIR = "plots"
LOG_FILE = f"{LOG_DIR}/advanced_fire_analysis.csv"
ALARM_WAV = "alarm.wav"

FRAME_SKIP = 3          # Sample 1 out of 3 frames (10 FPS at 30 FPS base)
HISTORY_SIZE = 20       # History buffer length
ALPHA_FLICKER = 80.0    # Variance normalization parameter for flicker tanh
BETA_GROWTH = 2.0       # Sensitivity parameter for spatial growth tanh

# Fused safety score weights (Section VI.E)
W_YOLO = 0.6
W_FLICKER = 0.2
W_GROWTH = 0.2

# Decision thresholds (Section VI.F)
FINAL_THRESH = 0.65     # Alarm activation threshold theta
REQUIRED_STREAK = 3     # Consecutive confirmation count k
COOLDOWN_SEC = 10.0     # Alarm cooldown window T_cd in seconds
TAU_IOU = 0.35          # Tracking IoU association threshold
MAX_LOST_FRAMES = 5     # Track coasting persistence window (frames)

# Ensure log directory exists
os.makedirs(LOG_DIR, exist_ok=True)

# Try loading audio alert
try:
    import simpleaudio as sa
    wave_obj = sa.WaveObject.from_wave_file(ALARM_WAV) if os.path.exists(ALARM_WAV) else None
    alarm_audio_available = wave_obj is not None
except Exception:
    wave_obj = None
    alarm_audio_available = False


class FireAnalyzer:
    """
    Tracks an individual fire/smoke region across time and computes
    temporal physical cues (luminance flicker and spatial growth).
    """
    def __init__(self, obj_id, cls_name, bbox, conf):
        self.obj_id = obj_id
        self.cls_name = cls_name
        self.bbox = bbox
        self.yolo_conf = conf

        self.brightness_stream = deque(maxlen=HISTORY_SIZE)
        self.area_stream = deque(maxlen=HISTORY_SIZE)

        self.flicker_score = 0.0
        self.growth_score = 0.0
        self.fusion_score = 0.0
        self.consecutive_streak = 0
        self.lost_frames = 0

    def update_analysis(self, frame, bbox, conf):
        """
        Updates tracking bounding box, confidence, and computes
        bounded flicker and spatial expansion scores.
        """
        self.bbox = bbox
        self.yolo_conf = conf
        self.lost_frames = 0

        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # 1. Temporal Flicker Analysis: ROI Grayscale Intensity Variance
        if x2 > x1 and y2 > y1:
            roi = frame[y1:y2, x1:x2]
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            b_t = float(np.mean(gray_roi))
            self.brightness_stream.append(b_t)

        if len(self.brightness_stream) >= 4:
            variance = float(np.var(self.brightness_stream))
            # Eq (6): Ft = tanh(sigma_t^2 / alpha)
            self.flicker_score = float(np.clip(np.tanh(variance / ALPHA_FLICKER), 0.0, 1.0))
        else:
            self.flicker_score = 0.0

        # 2. Spatial Growth Analysis: Bounding Box Area Expansion
        current_area = float((x2 - x1) * (y2 - y1))
        self.area_stream.append(current_area)

        if len(self.area_stream) >= 5 and self.area_stream[0] > 0:
            past_area = self.area_stream[0]
            diff_area = max(0.0, current_area - past_area)
            # Eq (8): Gt = tanh(max(0, At - At-n) / (beta * At-n + eps))
            growth_norm = diff_area / (BETA_GROWTH * past_area + 1e-6)
            self.growth_score = float(np.clip(np.tanh(growth_norm), 0.0, 1.0))
        else:
            self.growth_score = 0.0

        # 3. Fused Safety Score: Eq (9) St = wc * Ct + wf * Ft + wg * Gt
        if self.cls_name == "fire":
            self.fusion_score = (
                (W_YOLO * self.yolo_conf)
                + (W_FLICKER * self.flicker_score)
                + (W_GROWTH * self.growth_score)
            )
            thresh = FINAL_THRESH
        else:
            # For smoke, growth dominates flicker
            self.fusion_score = 0.7 * self.yolo_conf + 0.3 * self.growth_score
            thresh = FINAL_THRESH - 0.05

        # 4. Consecutive Confirmation Counter (Eq 10)
        if self.fusion_score >= thresh:
            self.consecutive_streak += 1
        else:
            self.consecutive_streak = 0


def calculate_iou(box1, box2):
    """Computes Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (
        ((box1[2] - box1[0]) * (box1[3] - box1[1]))
        + ((box2[2] - box2[0]) * (box2[3] - box2[1]))
        - inter
    )
    return inter / union if union > 0 else 0.0


def main(headless=False):
    print("🔥 Initializing FSNet-TF Temporal Fire & Smoke Detection System...")

    # Load ONNX Inference Session
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"❌ Failed to open video file at: {VIDEO_PATH}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"🎬 Video Source: {VIDEO_PATH} ({total_video_frames} frames @ {fps:.2f} FPS)")

    active_tracks = []
    next_id = 0
    last_alarm_time = -100.0
    frame_counter = 0

    # Initialize CSV Log
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Timestamp",
            "Frame",
            "ID",
            "Class",
            "YOLO_Conf",
            "Flicker_Score",
            "Growth_Score",
            "FINAL_SCORE",
            "Streak",
            "Alarm"
        ])

    start_exec_time = time.time()
    alarm_event_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_counter += 1
        if frame_counter % FRAME_SKIP != 0:
            continue

        video_time_sec = frame_counter / fps
        h, w = frame.shape[:2]

        # Preprocessing: resize to 416x416, RGB, float32, normalize [0, 1], CHW
        img = cv2.resize(frame, (416, 416))[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        outputs = session.run([output_name], {input_name: np.expand_dims(img, axis=0)})[0][0]

        # Candidate decoding with Non-Maximum Suppression (NMS)
        fire_boxes, fire_confs = [], []
        smoke_boxes, smoke_confs = [], []

        for det in outputs:
            obj_conf = float(det[4])
            p_fire = float(det[5])
            p_smoke = float(det[6])

            c_fire = obj_conf * p_fire
            c_smoke = obj_conf * p_smoke

            cx, cy, bw, bh = det[0], det[1], det[2], det[3]
            x1 = (cx - bw / 2.0) * (w / 416.0)
            y1 = (cy - bh / 2.0) * (h / 416.0)
            x2 = (cx + bw / 2.0) * (w / 416.0)
            y2 = (cy + bh / 2.0) * (h / 416.0)

            if c_fire >= 0.35:
                fire_boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                fire_confs.append(c_fire)
            if c_smoke >= 0.35:
                smoke_boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
                smoke_confs.append(c_smoke)

        cand_detections = []
        if fire_boxes:
            indices = cv2.dnn.NMSBoxes(fire_boxes, fire_confs, score_threshold=0.35, nms_threshold=0.45)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    bx, by, bw, bh = fire_boxes[int(idx)]
                    cand_detections.append(("fire", [bx, by, bx + bw, by + bh], fire_confs[int(idx)]))

        if smoke_boxes:
            indices = cv2.dnn.NMSBoxes(smoke_boxes, smoke_confs, score_threshold=0.35, nms_threshold=0.45)
            if len(indices) > 0:
                for idx in np.array(indices).flatten():
                    bx, by, bw, bh = smoke_boxes[int(idx)]
                    cand_detections.append(("smoke", [bx, by, bx + bw, by + bh], smoke_confs[int(idx)]))

        # Multi-Object Tracking Association via IoU
        matched_tracks = set()
        matched_dets = set()

        for d_idx, (cls_name, bbox, conf) in enumerate(cand_detections):
            best_iou = 0.0
            best_t_idx = -1
            for t_idx, trk in enumerate(active_tracks):
                if t_idx in matched_tracks or trk.cls_name != cls_name:
                    continue
                iou = calculate_iou(bbox, trk.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_t_idx = t_idx

            if best_iou >= TAU_IOU:
                active_tracks[best_t_idx].update_analysis(frame, bbox, conf)
                matched_tracks.add(best_t_idx)
                matched_dets.add(d_idx)

        # Track Coasting for unmatched tracks
        for t_idx, trk in enumerate(active_tracks):
            if t_idx not in matched_tracks:
                trk.lost_frames += 1
                trk.consecutive_streak = 0

        # Purge dead tracks exceeding coasting limit
        active_tracks = [t for t in active_tracks if t.lost_frames <= MAX_LOST_FRAMES]

        # Instantiate new tracks
        for d_idx, (cls_name, bbox, conf) in enumerate(cand_detections):
            if d_idx not in matched_dets:
                new_trk = FireAnalyzer(next_id, cls_name, bbox, conf)
                new_trk.update_analysis(frame, bbox, conf)
                active_tracks.append(new_trk)
                next_id += 1

        current_timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        frame_alarm_fired = False

        if active_tracks:
            for trk in active_tracks:
                if trk.lost_frames == 0:
                    x1, y1, x2, y2 = map(int, trk.bbox)

                    # Alarm activation: consecutive streak >= k AND cooldown window satisfied
                    is_alarm = "NO"
                    if trk.consecutive_streak >= REQUIRED_STREAK and (video_time_sec - last_alarm_time >= COOLDOWN_SEC):
                        is_alarm = "YES"
                        frame_alarm_fired = True
                        alarm_event_count += 1
                        print(f"🚨 [ALARM TRIGGERED] Time: {video_time_sec:.1f}s | Frame {frame_counter} | Track {trk.obj_id} ({trk.cls_name}) | Conf: {trk.yolo_conf:.2f}, Flicker: {trk.flicker_score:.2f}, Growth: {trk.growth_score:.2f} -> Fused Score: {trk.fusion_score:.2f} (Streak: {trk.consecutive_streak})")
                        if alarm_audio_available:
                            try:
                                wave_obj.play()
                            except Exception:
                                pass

                    with open(LOG_FILE, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            current_timestamp,
                            frame_counter,
                            trk.obj_id,
                            trk.cls_name,
                            f"{trk.yolo_conf:.2f}",
                            f"{trk.flicker_score:.2f}",
                            f"{trk.growth_score:.2f}",
                            f"{trk.fusion_score:.2f}",
                            trk.consecutive_streak,
                            is_alarm
                        ])

                    # Visualization overlays
                    if not headless:
                        color = (0, 0, 255) if is_alarm == "YES" else ((0, 165, 255) if trk.fusion_score >= FINAL_THRESH else (0, 255, 0))
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{trk.cls_name.upper()} #{trk.obj_id} [{trk.fusion_score:.2f}] Strk:{trk.consecutive_streak}"
                        cv2.putText(frame, label, (x1, max(15, y1 - 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                        detail = f"Flicker:{trk.flicker_score:.2f} | Growth:{trk.growth_score:.2f}"
                        cv2.putText(frame, detail, (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        else:
            with open(LOG_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    current_timestamp,
                    frame_counter,
                    "None",
                    "none",
                    "0.00",
                    "0.00",
                    "0.00",
                    "0.00",
                    0,
                    "NO"
                ])

        if frame_alarm_fired:
            last_alarm_time = video_time_sec

        if not headless:
            cv2.imshow("FSNet-TF Advanced Fire Detection", frame)
            if cv2.waitKey(1) == ord("q"):
                break

    cap.release()
    if not headless:
        cv2.destroyAllWindows()

    total_time = time.time() - start_exec_time
    print(f"\n✅ Processing Complete in {total_time:.2f}s ({frame_counter} video frames processed).")
    print(f"📊 Total Active Fire Tracks: {next_id}")
    print(f"🚨 Total Alarms Triggered: {alarm_event_count}")
    print(f"💾 Comprehensive Log Saved: {LOG_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FSNet-TF Video Inference")
    parser.add_argument("--headless", action="store_true", help="Run without opening GUI display window")
    args = parser.parse_args()
    main(headless=args.headless)
