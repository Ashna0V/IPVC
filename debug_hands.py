"""
SignBridge - Hand Detection Debugger
Run this FIRST to see exactly what's happening.
Press Q to quit.
"""

import cv2
import numpy as np
import time
from collections import deque

# ── Step 1: Test MediaPipe import ─────────────────────────
print("\n" + "="*50)
print("STEP 1: Checking MediaPipe...")
try:
    import mediapipe as mp
    print(f"  ✅ mediapipe version: {mp.__version__}")
except ImportError:
    print("  ❌ mediapipe not installed! Run: pip install mediapipe")
    exit()

# ── Step 2: Try NEW tasks API (what app.py uses) ──────────
print("\nSTEP 2: Testing tasks API (HandLandmarker)...")
USE_TASKS_API = False
landmarker = None

try:
    import os, urllib.request
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    MODEL_PATH = "hand_landmarker.task"
    if not os.path.exists(MODEL_PATH):
        print(f"  📥 Downloading model to {MODEL_PATH}...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("  ✅ Downloaded!")

    latest_result = None
    ts_ms = 0

    def cb(result, output_image, timestamp_ms):
        global latest_result
        latest_result = result

    options = HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.LIVE_STREAM,
        num_hands=1,
        min_hand_detection_confidence=0.3,   # lowered for easier detection
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
        result_callback=cb,
    )
    landmarker = HandLandmarker.create_from_options(options)
    USE_TASKS_API = True
    print("  ✅ Tasks API (HandLandmarker) ready!")

except Exception as e:
    print(f"  ⚠️  Tasks API failed: {e}")
    print("  → Falling back to legacy solutions API...")

# ── Step 3: Try LEGACY API as fallback ───────────────────
USE_LEGACY = False
hands_legacy = None

if not USE_TASKS_API:
    try:
        hands_legacy = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        USE_LEGACY = True
        print("  ✅ Legacy solutions.hands ready!")
    except Exception as e:
        print(f"  ❌ Legacy API also failed: {e}")
        exit()

# ── Step 4: Open Camera ───────────────────────────────────
print("\nSTEP 3: Opening camera...")
cap = None
for idx in range(3):
    try:
        c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if c.isOpened():
            ret, frame = c.read()
            if ret:
                cap = c
                print(f"  ✅ Camera {idx} opened! Frame size: {frame.shape}")
                break
        c.release()
    except:
        pass

if cap is None:
    print("  ❌ No camera found!")
    exit()

print("\n" + "="*50)
print("LIVE DEBUG — show your hand to the camera")
print("Watch the console for detection output")
print("Press Q to quit")
print("="*50 + "\n")

# ── Finger state display ──────────────────────────────────
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

def get_finger_states_normalized(lm):
    """Normalized finger detection — the correct way."""
    # Hand scale = wrist to middle MCP
    dx = lm[9].x - lm[0].x
    dy = lm[9].y - lm[0].y
    scale = max(np.sqrt(dx*dx + dy*dy), 0.01)

    def dist(a, b):
        return np.sqrt((lm[a].x-lm[b].x)**2 + (lm[a].y-lm[b].y)**2)

    # Thumb: tip(4) distance to pinky side(17) vs thumb MCP(2) to pinky side
    thumb = dist(4, 17)/scale > dist(2, 17)/scale * 0.9

    # Fingers: tip farther from wrist than PIP = extended
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    fingers = [dist(t, 0)/scale > dist(p, 0)/scale * 1.05 for t, p in zip(tips, pips)]

    return [thumb] + fingers

def classify(states):
    t, i, m, r, p = states
    if   not i and not m and not r and not p and not t:  return "A or E"
    elif not i and not m and not r and not p and t:      return "A (thumb out)"
    elif i and m and r and p and not t:                  return "B"
    elif i and m and r and p and t:                      return "5 / Open Hand"
    elif not i and not m and not r and not p and t:
        return "GOOD 👍" if True else "BAD 👎"
    elif i and not m and not r and not p and not t:      return "D (index up)"
    elif not i and not m and not r and p and not t:      return "I (pinky up)"
    elif i and not m and not r and not p and t:          return "L"
    elif i and m and not r and not p and not t:          return "V / Peace ✌️"
    elif i and m and r and not p and not t:              return "W"
    elif not i and not m and not r and p and t:          return "Y 🤙"
    else:                                                return f"? ({sum(states)} fingers)"

# ── Main loop ─────────────────────────────────────────────
frame_count = 0
detect_count = 0
last_print = time.time()

HAND_CONNECTIONS = frozenset([
    (0,1),(1,2),(2,3),(3,4),(5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),(13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),(0,5),(5,9),(9,13),(13,17),(0,17),
])

while True:
    ok, frame = cap.read()
    if not ok:
        continue

    frame = cv2.flip(frame, 1)
    frame_count += 1
    h, w = frame.shape[:2]

    lm_list = None

    # ── Tasks API path ────────────────────────────────────
    if USE_TASKS_API:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms += 33
        try:
            landmarker.detect_async(mp_image, ts_ms)
        except Exception as e:
            print(f"detect_async error: {e}")

        if latest_result and latest_result.hand_landmarks:
            detect_count += 1
            raw = latest_result.hand_landmarks[0]
            class LM:
                pass
            lm_list = []
            for l in raw:
                obj = LM()
                obj.x, obj.y, obj.z = l.x, l.y, l.z
                lm_list.append(obj)

            # Draw skeleton
            pts = [(int(l.x*w), int(l.y*h)) for l in lm_list]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (0,200,100), 2)
            for pt in pts:
                cv2.circle(frame, pt, 5, (0,255,150), -1)

    # ── Legacy API path ───────────────────────────────────
    elif USE_LEGACY:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_legacy.process(rgb)
        if results.multi_hand_landmarks:
            detect_count += 1
            hl = results.multi_hand_landmarks[0]

            class LM:
                pass
            lm_list = []
            for l in hl.landmark:
                obj = LM()
                obj.x, obj.y, obj.z = l.x, l.y, l.z
                lm_list.append(obj)

            # Draw using mediapipe drawing
            mp.solutions.drawing_utils.draw_landmarks(
                frame, hl, mp.solutions.hands.HAND_CONNECTIONS)

    # ── Show results on frame ─────────────────────────────
    if lm_list:
        states = get_finger_states_normalized(lm_list)
        gesture = classify(states)
        fingers_str = " ".join([("✅" if s else "❌") for s in states])

        # Show on frame
        cv2.putText(frame, f"Gesture: {gesture}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,100), 2)
        cv2.putText(frame, f"T:{int(states[0])} I:{int(states[1])} M:{int(states[2])} R:{int(states[3])} P:{int(states[4])}",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        # Print every 0.5s
        if time.time() - last_print > 0.5:
            print(f"  🖐  Detected! Fingers [{fingers_str}] → {gesture}")
            last_print = time.time()
    else:
        cv2.putText(frame, "NO HAND DETECTED", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
        cv2.putText(frame, "Show your hand clearly to camera", (10, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,255), 1)

        if time.time() - last_print > 1.0:
            rate = detect_count / max(frame_count, 1) * 100
            print(f"  ❌ No hand | {frame_count} frames | {rate:.0f}% detection rate")
            last_print = time.time()

    # Stats overlay
    rate = detect_count / max(frame_count, 1) * 100
    api  = "Tasks API" if USE_TASKS_API else "Legacy API"
    cv2.putText(frame, f"{api} | Detection: {rate:.0f}%", (10, h-15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)

    cv2.imshow("SignBridge Debug — Press Q to quit", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nDone. Total frames: {frame_count}, Detections: {detect_count} ({detect_count/max(frame_count,1)*100:.0f}%)")