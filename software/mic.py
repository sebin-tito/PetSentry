"""
Live PetSentry demo — MP4 video or webcam input,
masked dog motion event counting, YAMNet audio classification,
SSD MobileNet V2 dog vision detection, memory crash protection,
and Telegram alert notifications.

Install once:
    pip install -r requirements.txt
"""

import os
from dotenv import load_dotenv

load_dotenv()  # Read local secrets from .env; .env must never be committed.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import numpy as np
import serial
import threading
import time
import csv
from collections import deque
import requests
import tensorflow as tf
import tensorflow_hub as hub
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# ==============================================================================
# CONFIGURATION - TWEAK HERE
# ==============================================================================
# Set to "test_dog.mp4" (or your video file name) OR set to 0 for live webcam
VIDEO_SOURCE = "ai video.mp4"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_ENABLED = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)
if not TELEGRAM_ENABLED:
    print("[Telegram disabled] Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in your local .env file.")

# --- Disturbance Thresholds (10-Second Rolling Window) ---
WINDOW_SECONDS = 10.0
MIN_MOTION_EVENTS = 2   # Requires 2 high-motion spikes within 10s
MIN_AUDIO_EVENTS = 3    # Requires 3 dog audio events within 10s
MOTION_DEBOUNCE = 0.8   # Minimum seconds between motion event counts

# ---------------- TensorFlow Memory Safety Patch ----------------
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print(f"[TF GPU config note] {e}")

# ---------------- Telegram Communication ----------------
def send_telegram_alert(message):
    if not TELEGRAM_ENABLED:
        return
    def _send():
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN.strip()}/sendMessage"
        try:
            requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID.strip(), "text": message}, timeout=5)
        except Exception as e:
            print(f"[Telegram send failed] {e}")
    threading.Thread(target=_send, daemon=True).start()

def send_telegram_photo(image_path, caption):
    if not TELEGRAM_ENABLED:
        return
    def _send():
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN.strip()}/sendPhoto"
        try:
            with open(image_path, "rb") as f:
                requests.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID.strip(), "caption": caption},
                    files={"photo": f},
                    timeout=10,
                )
        except Exception as e:
            print(f"[Telegram photo send failed] {e}")
    threading.Thread(target=_send, daemon=True).start()


# ---------------- Shared Audio State ----------------

SERIAL_PORT = "COM3"
SERIAL_BAUD = 921600
RAW_SR = 16000

audio_rms = 0.0
audio_events = 0
audio_lock = threading.Lock()

AUDIO_THRESHOLD = 0.05
_was_above = False
event_timestamps = []

audio_raw_blocks = deque(maxlen=40)

# ---------------- Shared Vision & Classification State ----------------

current_top_class = "..."
current_top_score = 0.0
is_dog_sound = False

DOG_SOUND_CLASSES = {
    "Bark", "Bow-wow", "Yip", "Howl",
    "Growling", "Whimper (dog)", "Dog"
}
DOG_CONFIDENCE_THRESHOLD = 0.15

# SSD Vision Parameters
DOG_VISUAL_CLASS = 18
DOG_VISUAL_THRESHOLD = 0.50
is_dog_visible = False
current_dog_score = 0.0
latest_dog_boxes = []

state_lock = threading.Lock()
latest_frame = None
current_motion_pct = 0.0
current_motion_label = "unknown"
last_disturbance_time = None
start_time = time.time()


# ---------------- ESP32 SERIAL AUDIO INPUT ----------------

def serial_audio_reader(ser):
    global audio_rms, audio_events, _was_above

    print("Receiving audio from ESP32...")
    carry = b""

    while ser.is_open:
        try:
            data = ser.read(1024)

            if not data:
                continue

            data = carry + data

            if len(data) % 2:
                carry = data[-1:]
                data = data[:-1]
            else:
                carry = b""

            if not data:
                continue

            block = np.frombuffer(data, dtype="<i2")
            block = block.astype(np.float32) / 32768.0

            rms = float(np.sqrt(np.mean(block ** 2)))

            with audio_lock:
                audio_rms = rms
                audio_raw_blocks.append(block)

                is_above = rms > AUDIO_THRESHOLD

                if is_above and not _was_above:
                    with state_lock:
                        dog_now = is_dog_sound

                    if dog_now:
                        audio_events += 1
                        event_timestamps.append(time.time())

                _was_above = is_above

        except Exception as e:
            if ser.is_open:
                print(f"[Serial audio error] {e}")
            break


def start_audio_stream():
    try:
        print(f"Connecting to INMP441 through {SERIAL_PORT}...")

        ser = serial.Serial(
            SERIAL_PORT,
            SERIAL_BAUD,
            timeout=1
        )

        time.sleep(2)
        ser.reset_input_buffer()

        threading.Thread(
            target=serial_audio_reader,
            args=(ser,),
            daemon=True
        ).start()

        print("INMP441 audio input started.")
        return ser

    except Exception as e:
        print(f"[Audio warning] Could not connect to ESP32: {e}")
        return None


# ---------------- Audio Processing ----------------

def resample_to_16k(audio, orig_sr=RAW_SR, target_sr=16000):
    if orig_sr == target_sr:
        return audio.astype(np.float32)

    duration = len(audio) / orig_sr
    target_len = int(duration * target_sr)

    if target_len < 1:
        return np.zeros(1, dtype=np.float32)

    x_old = np.linspace(0, duration, num=len(audio))
    x_new = np.linspace(0, duration, num=target_len)

    return np.interp(x_new, x_old, audio).astype(np.float32)


def yamnet_worker():
    global current_top_class, current_top_score, is_dog_sound

    print("Loading YAMNet audio classifier...")

    model = hub.load("https://tfhub.dev/google/yamnet/1")

    class_map_path = model.class_map_path().numpy().decode("utf-8")

    with open(class_map_path, newline="") as f:
        class_names = [
            row["display_name"]
            for row in csv.DictReader(f)
        ]

    print("YAMNet ready.")

    while True:
        time.sleep(0.48)

        with audio_lock:
            if not audio_raw_blocks:
                continue

            chunk = np.concatenate(list(audio_raw_blocks))

        audio_16k = resample_to_16k(chunk)

        try:
            scores, _, _ = model(audio_16k)
        except Exception as e:
            print(f"[YAMNet inference error] {e}")
            continue

        mean_scores = np.mean(scores.numpy(), axis=0)
        top_indices = np.argsort(mean_scores)[::-1][:5]

        top_class = class_names[top_indices[0]]
        top_score = float(mean_scores[top_indices[0]])

        dog_hit = any(
            class_names[i] in DOG_SOUND_CLASSES
            and mean_scores[i] >= DOG_CONFIDENCE_THRESHOLD
            for i in top_indices
        )

        with state_lock:
            current_top_class = top_class
            current_top_score = top_score
            is_dog_sound = dog_hit

# ---------------- Vision Processing (SSD MobileNet V2) ----------------
def ssd_vision_worker():
    global is_dog_visible, current_dog_score, latest_dog_boxes

    print("Loading SSD MobileNet V2 object detector...")
    ssd_model = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")
    print("SSD MobileNet V2 ready.")

    while True:
        time.sleep(0.4)
        with state_lock:
            if latest_frame is None:
                continue
            small_frame = cv2.resize(latest_frame, (320, 320))
            frame_rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        input_tensor = tf.convert_to_tensor(frame_rgb, dtype=tf.uint8)[tf.newaxis, ...]

        try:
            detections = ssd_model(input_tensor)
        except Exception as e:
            print(f"[SSD MobileNet error] {e}")
            continue

        boxes = detections["detection_boxes"][0].numpy()
        classes = detections["detection_classes"][0].numpy().astype(int)
        scores = detections["detection_scores"][0].numpy()

        best_score = 0.0
        dog_boxes = []

        for i in range(len(scores)):
            if classes[i] == DOG_VISUAL_CLASS and scores[i] >= DOG_VISUAL_THRESHOLD:
                if scores[i] > best_score:
                    best_score = float(scores[i])
                dog_boxes.append(boxes[i])

        with state_lock:
            is_dog_visible = best_score >= DOG_VISUAL_THRESHOLD
            current_dog_score = best_score
            latest_dog_boxes = dog_boxes

# ---------------- Telegram Listener ----------------
def telegram_listener():
    offset = None
    my_chat_id = TELEGRAM_CHAT_ID.strip()
    base_url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN.strip()}"

    while True:
        try:
            params = {"timeout": 30}
            if offset is not None:
                params["offset"] = offset
            resp = requests.get(f"{base_url}/getUpdates", params=params, timeout=35)
            data = resp.json()
        except Exception as e:
            print(f"[Telegram listener error] {e}")
            time.sleep(5)
            continue

        for update in data.get("result", []):
            offset = update["update_id"] + 1
            msg = update.get("message", {})
            chat_id = str(msg.get("chat", {}).get("id", ""))
            text = msg.get("text", "").strip().lower()

            if chat_id != my_chat_id:
                continue

            if text == "/status":
                with state_lock:
                    motion_pct = current_motion_pct
                    motion_label = current_motion_label
                    last_dist = last_disturbance_time
                    uptime_s = time.time() - start_time
                    top_class = current_top_class
                    top_score = current_top_score
                    dog_sound = is_dog_sound
                    dog_vis = is_dog_visible
                    dog_score = current_dog_score

                with audio_lock:
                    rms_now = audio_rms

                last_dist_str = "none yet" if last_dist is None else f"{(time.time()-last_dist)/60:.0f} min ago"
                hrs, rem = divmod(int(uptime_s), 3600)
                mins, secs = divmod(rem, 60)

                status_msg = (
                    "🐾 PetSentry Status\n"
                    f"Dog Motion: {motion_label} ({motion_pct:.2f}%)\n"
                    f"Audio RMS: {rms_now:.3f}\n"
                    f"Audio Class: {top_class} ({top_score:.2f}) {'[DOG SOUND]' if dog_sound else ''}\n"
                    f"Dog Visual: {'YES' if dog_vis else 'NO'} ({dog_score:.0%})\n"
                    f"Last disturbance: {last_dist_str}\n"
                    f"Uptime: {hrs}h {mins}m {secs}s"
                )
                send_telegram_alert(status_msg)

            elif text == "/look":
                with state_lock:
                    frame_copy = None if latest_frame is None else latest_frame.copy()
                    boxes_copy = list(latest_dog_boxes)
                    score_copy = current_dog_score

                if frame_copy is None:
                    send_telegram_alert("No frame available yet, try again in a second.")
                else:
                    h, w, _ = frame_copy.shape
                    for box in boxes_copy:
                        ymin, xmin, ymax, xmax = box
                        pt1 = (int(xmin * w), int(ymin * h))
                        pt2 = (int(xmax * w), int(ymax * h))
                        cv2.rectangle(frame_copy, pt1, pt2, (0, 255, 0), 2)
                        cv2.putText(frame_copy, f"Dog {score_copy:.0%}", (pt1[0], max(pt1[1]-10, 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    snap_path = f"look_{int(time.time())}.jpg"
                    cv2.imwrite(snap_path, frame_copy)
                    send_telegram_photo(snap_path, "Here's the current view.")

# ---------------- Main Loop ----------------
def main():
    stream = start_audio_stream()
    threading.Thread(target=yamnet_worker, daemon=True).start()
    threading.Thread(target=ssd_vision_worker, daemon=True).start()
    if TELEGRAM_ENABLED:
        threading.Thread(target=telegram_listener, daemon=True).start()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Could not open video source: {VIDEO_SOURCE}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_delay = int(1000 / fps) if (isinstance(VIDEO_SOURCE, str) and fps > 0) else 1

    ret, prev = cap.read()
    if not ret:
        print("Failed to read initial frame.")
        return

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    history = []
    HISTORY_LEN = 150

    low_thr, high_thr = 2.0, 10.0
    disturbance_active = False

    # Event tracking buffers
    motion_timestamps = []
    last_motion_spike_time = 0.0

    global latest_frame, current_motion_pct, current_motion_label, last_disturbance_time

    print(f"Running PetSentry on {VIDEO_SOURCE}. Press 'q' to quit, 'c' to recalibrate.")

    while True:
        ret, frame = cap.read()
        
        # Auto-loop video file
        if not ret:
            if isinstance(VIDEO_SOURCE, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret:
                    break
            else:
                break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, prev_gray)
        _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        prev_gray = gray

        with state_lock:
            latest_frame = frame
            top_class_now = current_top_class
            top_score_now = current_top_score
            dog_sound_now = is_dog_sound
            dog_vis_now = is_dog_visible
            dog_score_now = current_dog_score
            boxes_now = list(latest_dog_boxes)

        # ---------------- MASKED DOG MOTION (ROI) ----------------
        if dog_vis_now and len(boxes_now) > 0:
            h, w = thresh.shape
            dog_mask = np.zeros((h, w), dtype=np.uint8)
            for box in boxes_now:
                ymin, xmin, ymax, xmax = box
                pt1 = (int(xmin * w), int(ymin * h))
                pt2 = (int(xmax * w), int(ymax * h))
                cv2.rectangle(dog_mask, pt1, pt2, 255, -1)

            dog_thresh = cv2.bitwise_and(thresh, thresh, mask=dog_mask)
            total_dog_pixels = (dog_mask > 0).sum()
            pct_changed = (100.0 * (dog_thresh > 0).sum() / total_dog_pixels) if total_dog_pixels > 0 else 0.0
        else:
            pct_changed = 0.0

        history.append(pct_changed)
        if len(history) > HISTORY_LEN:
            history.pop(0)

        if not dog_vis_now:
            label, color = "no dog detected", (140, 140, 140)
        elif pct_changed < low_thr:
            label, color = "dog resting", (140, 140, 140)
        elif pct_changed < high_thr:
            label, color = "normal dog motion", (100, 200, 120)
        else:
            label, color = "high-intensity dog motion", (60, 90, 230)

        with state_lock:
            current_motion_pct = pct_changed
            current_motion_label = label

        # ---------------- ROLLING EVENT COUNTERS ----------------
        now = time.time()
        cutoff = now - WINDOW_SECONDS

        # 1. Motion Spike Counter
        if label == "high-intensity dog motion":
            if (now - last_motion_spike_time) >= MOTION_DEBOUNCE:
                motion_timestamps.append(now)
                last_motion_spike_time = now

        while motion_timestamps and motion_timestamps[0] < cutoff:
            motion_timestamps.pop(0)

        recent_motion_count = len(motion_timestamps)

        # 2. Audio Event Counter
        with audio_lock:
            rms_now = audio_rms
            events_now = audio_events
            while event_timestamps and event_timestamps[0] < cutoff:
                event_timestamps.pop(0)
            recent_audio_count = len(event_timestamps)

        # 3. Dual-Trigger Evaluation
        has_enough_motion = recent_motion_count >= MIN_MOTION_EVENTS
        has_enough_audio = recent_audio_count >= MIN_AUDIO_EVENTS

        if has_enough_motion and has_enough_audio:
            if not disturbance_active:
                msg = (f"🚨 DISTURBANCE DETECTED! "
                       f"Motion spikes: {recent_motion_count}/{MIN_MOTION_EVENTS} | "
                       f"Audio events: {recent_audio_count}/{MIN_AUDIO_EVENTS} in last {int(WINDOW_SECONDS)}s")
                print(f"[{time.strftime('%H:%M:%S')}] {msg}")

                snapshot_frame = frame.copy()
                h, w, _ = snapshot_frame.shape
                for box in boxes_now:
                    ymin, xmin, ymax, xmax = box
                    pt1 = (int(xmin * w), int(ymin * h))
                    pt2 = (int(xmax * w), int(ymax * h))
                    cv2.rectangle(snapshot_frame, pt1, pt2, (0, 255, 0), 2)

                snapshot_path = f"disturbance_{int(time.time())}.jpg"
                cv2.imwrite(snapshot_path, snapshot_frame)
                send_telegram_photo(snapshot_path, msg)

                with state_lock:
                    last_disturbance_time = time.time()
                disturbance_active = True
        else:
            disturbance_active = False

        # ---------------- OVERLAY DISPLAY ----------------
        overlay = frame.copy()
        h, w, _ = overlay.shape

        for box in boxes_now:
            ymin, xmin, ymax, xmax = box
            pt1 = (int(xmin * w), int(ymin * h))
            pt2 = (int(xmax * w), int(ymax * h))
            cv2.rectangle(overlay, pt1, pt2, (0, 255, 0), 2)
            cv2.putText(overlay, f"Dog {dog_score_now:.0%}", (pt1[0], max(pt1[1] - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.putText(overlay, f"Motion Spikes (10s): {recent_motion_count}/{MIN_MOTION_EVENTS} [{label}]", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Audio Events (10s): {recent_audio_count}/{MIN_AUDIO_EVENTS} (RMS: {rms_now:.3f})", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 200, 100), 2, cv2.LINE_AA)
        cv2.putText(overlay, f"Sound: {top_class_now} ({top_score_now:.2f}) {'[DOG]' if dog_sound_now else ''}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 90, 230) if dog_sound_now else (150, 150, 150), 2, cv2.LINE_AA)

        if disturbance_active:
            cv2.putText(overlay, "DISTURBANCE DETECTED!", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("PetSentry live demo", overlay)

        key = cv2.waitKey(frame_delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and len(history) > 10:
            arr = np.array(history)
            low_thr, high_thr = np.percentile(arr, [50, 90])
            print(f"Recalibrated: low={low_thr:.2f}%  high={high_thr:.2f}%")

    cap.release()
    cv2.destroyAllWindows()
    if stream and stream.is_open:
        stream.close()
        print("ESP32 audio connection closed.")

if __name__ == "__main__":
    main()