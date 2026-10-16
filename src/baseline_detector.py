import cv2
import numpy as np
import onnxruntime as ort
import time
from datetime import datetime
from collections import deque
import os
import argparse
import requests

MODEL_PATH = "model/best.onnx"
VIDEO_PATH = "video/testing.mp4"
IMG_SIZE = 416
CONF_THRESHOLD = 0.60
REQUIRED_STREAK = 10
FRAME_SKIP = 20

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")


def send_telegram_alert(message):
    if not BOT_TOKEN or not CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message}
    try:
        requests.post(url, data=payload, timeout=5)
    except Exception:
        pass


def main(headless=False):
    detections_queue = deque(maxlen=REQUIRED_STREAK)

    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    try:
        import simpleaudio as sa
        wave_obj = sa.WaveObject.from_wave_file("alarm.wav") if os.path.exists("alarm.wav") else None
        alarm_enabled = wave_obj is not None
    except Exception:
        wave_obj = None
        alarm_enabled = False

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Could not open video file: {VIDEO_PATH}")
        return

    print("Running baseline YOLOv5n detection on video...\n")

    frame_counter = 0
    last_alarm_time = 0
    cooldown = 10

    while True:
        ret, frame = cap.read()
        if not ret:
            print("\nFinished processing video.")
            break

        frame_counter += 1
        if frame_counter % FRAME_SKIP != 0:
            continue

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = img[:, :, ::-1].astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)

        outputs = session.run(None, {input_name: img})[0]
        predictions = outputs[0]

        fire_confidences = []
        for det in predictions:
            obj_conf = float(det[4])
            fire_p = float(det[5])
            conf = obj_conf * fire_p
            if conf >= 0.10:
                fire_confidences.append(conf)

        if fire_confidences:
            max_conf = max(fire_confidences)
            detections_queue.append(max_conf)
            print(f"{timestamp} | Fire Probability: {max_conf * 100:.1f}%")
        else:
            detections_queue.append(0.0)
            print(f"{timestamp} | No Fire Detected")

        now = time.time()

        if (
            len(detections_queue) == REQUIRED_STREAK
            and all(c >= CONF_THRESHOLD for c in detections_queue)
            and now - last_alarm_time > cooldown
        ):
            print(f"\n{timestamp} | FIRE DETECTED — ALARM TRIGGERED\n")
            if alarm_enabled:
                wave_obj.play()
            send_telegram_alert(
                f"🔥 FIRE DETECTED!\n"
                f"Time: {timestamp}\n"
                f"Confidence Score: {max_conf:.2f}\n"
                f"Device: Edge Camera"
            )
            last_alarm_time = now
            detections_queue.clear()

        if not headless:
            cv2.imshow("🔥 Fire Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if not headless:
        cv2.destroyAllWindows()
    print("\nDetection stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline YOLOv5n Detector")
    parser.add_argument("--headless", action="store_true", help="Run without GUI")
    args = parser.parse_args()
    main(headless=args.headless)
