"""
SignBridge — Model Training Script (FINAL)
==========================================
Works with Python 3.11 + mediapipe 0.10.9

USAGE
-----
  python train_model.py

MENU
----
  1  Collect webcam data  (press A-Z to label, SPACE to capture, Q to quit)
  2  Train MLP model
  3  Add more data to existing dataset
  4  Exit
"""

import os, sys, json, urllib.request
from collections import Counter

try:
    import cv2
    import numpy as np
except ImportError as e:
    sys.exit(f"Missing: pip install opencv-python numpy\n({e})")

try:
    import mediapipe as mp
    _has_solutions = hasattr(mp, 'solutions')
except ImportError:
    sys.exit("Missing: pip install mediapipe==0.10.9")

DATA_FILE  = os.path.join("data",   "landmark_data.json")
MODEL_PATH = os.path.join("models", "asl_mlp_model.h5")
ENC_PATH   = os.path.join("models", "label_encoder.pkl")
TASK_FILE  = "hand_landmarker.task"

# ── Setup hand detector (try solutions first, fallback to Tasks API) ────────
def make_detector():
    """Returns (detector, mode) where mode is 'solutions' or 'tasks'"""
    if _has_solutions:
        try:
            hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.5,
            )
            print("✅ Using mp.solutions.hands")
            return hands, "solutions"
        except Exception as e:
            print(f"solutions failed: {e}")

    # Fallback: Tasks API
    print("⚠️  mp.solutions not available, trying Tasks API...")
    if not download_task_model():
        return None, None
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
        options = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=TASK_FILE),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        lm = HandLandmarker.create_from_options(options)
        print("✅ Using Tasks API HandLandmarker")
        return lm, "tasks"
    except Exception as e:
        print(f"❌ Tasks API also failed: {e}")
        print("\n💡 You are on Python 3.14 — please use Python 3.11:")
        print("   py -3.11 -m venv venv311")
        print("   venv311\\Scripts\\activate")
        print("   pip install mediapipe==0.10.9 flask opencv-python numpy tensorflow scikit-learn")
        return None, None


def download_task_model():
    if os.path.exists(TASK_FILE):
        return True
    print("📥 Downloading hand landmark model (~8MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    try:
        urllib.request.urlretrieve(url, TASK_FILE)
        print("✅ Downloaded!")
        return True
    except Exception as e:
        print(f"❌ Download failed: {e}")
        return False


# ── Drawing ─────────────────────────────────────────────────────────────────
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (5,6),(6,7),(7,8),
    (9,10),(10,11),(11,12),
    (13,14),(14,15),(15,16),
    (17,18),(18,19),(19,20),
    (0,5),(5,9),(9,13),(13,17),(0,17),
]

def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0,200,100), 2)
    for pt in pts:
        cv2.circle(frame, pt, 4, (0,255,150), -1)
        cv2.circle(frame, pt, 4, (255,255,255), 1)


def get_landmarks(detector, mode, frame):
    """Returns list of landmark objects or None."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    if mode == "solutions":
        results = detector.process(rgb)
        if results.multi_hand_landmarks:
            return results.multi_hand_landmarks[0].landmark
        return None

    elif mode == "tasks":
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect(mp_image)
        if result.hand_landmarks:
            return result.hand_landmarks[0]
        return None

    return None


# ── 1. Data Collection ───────────────────────────────────────────────────────
def collect(append_mode=False):
    detector, mode = make_detector()
    if detector is None:
        return

    os.makedirs("data", exist_ok=True)

    # Load existing data
    existing_features, existing_labels = [], []
    if append_mode and os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE) as f:
                raw = json.load(f)
            existing_features = raw.get("features", [])
            existing_labels   = raw.get("labels", [])
            print(f"  Loaded {len(existing_features)} existing samples")
        except Exception:
            pass

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    data, labels = list(existing_features), list(existing_labels)
    label        = None
    flash        = 0

    print("\n" + "="*45)
    print("  DATA COLLECTION")
    print("="*45)
    print("  Press A-Z  →  set current label")
    print("  SPACE      →  capture sample")
    print("  Q / ESC    →  quit and save")
    print("  Aim for 25-40 samples per letter")
    print("="*45 + "\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        lms      = get_landmarks(detector, mode, frame)
        features = None
        if lms:
            features = [c for lm in lms for c in (lm.x, lm.y, lm.z)]
            draw_hand(frame, lms)

        # Flash on capture
        if flash > 0:
            ov = frame.copy()
            cv2.rectangle(ov, (0,0), (frame.shape[1], frame.shape[0]), (0,255,0), -1)
            cv2.addWeighted(ov, 0.3, frame, 0.7, 0, frame)
            flash -= 1

        # HUD
        label_count = labels.count(label) if label else 0
        cv2.putText(frame,
            f"Label: {label or 'NONE'}  |  This: {label_count}  |  Total: {len(data)}",
            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,100), 2)

        if label and features:
            cv2.putText(frame, "SPACE = capture", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,0), 1)
        elif label:
            cv2.putText(frame, "No hand detected", (10,60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,100,255), 1)

        # Class summary at bottom
        if labels:
            counts  = Counter(labels)
            summary = "  ".join(f"{k}:{v}" for k,v in sorted(counts.items()))
            cv2.putText(frame, summary[:90], (10, frame.shape[0]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)

        cv2.imshow("SignBridge — Data Collection  (Q to quit)", frame)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        elif 65 <= k <= 90:
            label = chr(k)
            print(f"  Label → {label}")
        elif 97 <= k <= 122:
            label = chr(k).upper()
            print(f"  Label → {label}")
        elif k == 32 and label and features:
            data.append(features)
            labels.append(label)
            flash = 5
            cnt = labels.count(label)
            print(f"  ✅  {label}  ({cnt} samples)")

    cap.release()
    cv2.destroyAllWindows()
    if mode == "tasks":
        try: detector.close()
        except: pass

    if data:
        with open(DATA_FILE, "w") as f:
            json.dump({"features": data, "labels": labels}, f)
        counts = Counter(labels)
        print(f"\n  💾 Saved {len(data)} total samples → {DATA_FILE}")
        print(f"  Per class: { {k: counts[k] for k in sorted(counts)} }")
        low = [k for k,v in counts.items() if v < 15]
        if low:
            print(f"\n  ⚠️  Low samples for: {low}")
            print("     Re-collect these letters for better accuracy (aim 25+)")
    else:
        print("\n  No data captured.")


# ── 2. Train ─────────────────────────────────────────────────────────────────
def train():
    if not os.path.exists(DATA_FILE):
        sys.exit(f"No data file found: {DATA_FILE}\nRun option 1 first.")

    try:
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing   import LabelEncoder
        import pickle
    except ImportError as e:
        sys.exit(f"Missing: pip install tensorflow scikit-learn\n({e})")

    with open(DATA_FILE) as f:
        raw = json.load(f)

    X    = np.array(raw["features"], dtype="float32")
    le   = LabelEncoder()
    y_int = le.fit_transform(raw["labels"])
    y    = keras.utils.to_categorical(y_int)

    print(f"\n  Dataset : {len(X)} samples")
    print(f"  Classes : {len(le.classes_)} → {list(le.classes_)}")

    counts = Counter(raw["labels"])
    low    = [k for k,v in counts.items() if v < 10]
    if low:
        print(f"  ⚠️  Very low data for: {low} — accuracy may suffer")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_int
    )

    model = keras.Sequential([
        keras.layers.Input(shape=(63,)),
        keras.layers.Dense(256, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64,  activation="relu"),
        keras.layers.Dense(len(le.classes_), activation="softmax"),
    ])
    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    model.summary()

    os.makedirs("models", exist_ok=True)
    cbs = [
        keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, verbose=1),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True, verbose=1),
    ]

    print("\n  Training...\n")
    model.fit(X_tr, y_tr,
              validation_data=(X_te, y_te),
              epochs=60, batch_size=32,
              callbacks=cbs, verbose=1)

    with open(ENC_PATH, "wb") as f:
        pickle.dump(le, f)

    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    print(f"\n  ✅  Test accuracy : {acc:.2%}")
    print(f"  Model   → {MODEL_PATH}")
    print(f"  Encoder → {ENC_PATH}")
    print("\n  Restart app.py — it will auto-load the new model!")
    print("  Or POST to /api/reload_model to hot-reload without restarting.")


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n╔═══════════════════════════════════════╗")
    print("║   SignBridge  —  Model Training        ║")
    print("╚═══════════════════════════════════════╝\n")
    print("  1  Collect webcam data (fresh start)")
    print("  2  Train MLP model")
    print("  3  Add MORE data to existing dataset")
    print("  4  Exit\n")
    c = input("  Choose: ").strip()
    if   c == "1": collect(append_mode=False)
    elif c == "2": train()
    elif c == "3": collect(append_mode=True)
    else:          print("Bye!")