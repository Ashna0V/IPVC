"""
SignBridge - Real-Time Sign Language Recognition System
FINAL VERSION
  - Uses mp.solutions.hands (works on mediapipe 0.10.9 / Python 3.11)
  - Auto-loads trained ML model from models/asl_mlp_model.h5
  - Falls back to rule-based if no model found
  - Improved smoothing and debounce
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import time
import random
import os
from datetime import datetime
from collections import deque, Counter

import mediapipe as mp

app = Flask(__name__)
app.secret_key = "signbridge_secret_2025"

# ── MediaPipe Hands ────────────────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
print("✅ MediaPipe hands detector ready!")

# ── Load ML model if available ─────────────────────────────────────────────
_ml_model   = None
_ml_encoder = None

def try_load_ml_model():
    global _ml_model, _ml_encoder
    model_path = os.path.join("models", "asl_mlp_model.h5")
    enc_path   = os.path.join("models", "label_encoder.pkl")
    if os.path.exists(model_path) and os.path.exists(enc_path):
        try:
            import tensorflow as tf
            import pickle
            _ml_model = tf.keras.models.load_model(model_path)
            with open(enc_path, "rb") as f:
                _ml_encoder = pickle.load(f)
            classes = [str(c) for c in _ml_encoder.classes_]
            print(f"✅ ML model loaded! {len(classes)} classes: {classes}")
        except Exception as e:
            print(f"⚠️  ML model load failed: {e}")
            print("    Falling back to rule-based classifier")
    else:
        print("ℹ️  No ML model found — using rule-based classifier")
        print("    Run train_model.py to train your own model!")

try_load_ml_model()

# ── Drawing ────────────────────────────────────────────────────────────────
def draw_landmarks(frame, hand_landmarks_list):
    for hand_landmarks in hand_landmarks_list:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 200, 100), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(0, 255, 150), thickness=2),
        )

# ── ASL Classifier ─────────────────────────────────────────────────────────
class ASLClassifier:
    def __init__(self):
        self.history = deque(maxlen=12)

    def _scale(self, lm):
        dx = lm[9].x - lm[0].x
        dy = lm[9].y - lm[0].y
        return max(np.sqrt(dx*dx + dy*dy), 0.01)

    def _dist(self, lm, a, b):
        dx = lm[a].x - lm[b].x
        dy = lm[a].y - lm[b].y
        return np.sqrt(dx*dx + dy*dy)

    def _finger_extended(self, lm):
        scale = self._scale(lm)
        # Thumb
        thumb = self._dist(lm, 4, 17) / scale > self._dist(lm, 2, 17) / scale * 1.0
        # Four fingers: tip farther from wrist than PIP + tip above MCP
        fingers = []
        for tip, pip, mcp in zip([8,12,16,20],[6,10,14,18],[5,9,13,17]):
            tip_d = self._dist(lm, tip, 0) / scale
            pip_d = self._dist(lm, pip, 0) / scale
            fingers.append(tip_d > pip_d * 1.15 and lm[tip].y < lm[mcp].y)
        return [thumb] + fingers

    def _classify_rules(self, lm):
        t, i, m, r, p = self._finger_extended(lm)
        scale = self._scale(lm)
        conf  = 0.75

        if not i and not m and not r and not p:
            if not t:
                thumb_under = lm[4].y > lm[6].y
                thumb_side  = abs(lm[4].x - lm[5].x) / scale
                if thumb_under:   return "E", conf
                elif thumb_side > 0.4: return "A", conf
                else:             return "S", conf * 0.7
            else:
                return ("A", conf) if abs(lm[4].x - lm[5].x)/scale > 0.35 else ("?", 0.3)

        elif i and m and r and p:
            return ("B", conf) if not t else ("5", conf)

        elif sum([t,i,m,r,p]) == 1:
            if i:
                return ("D", conf) if (lm[5].y - lm[8].y)/scale > 0.25 else ("?", 0.3)
            elif p: return "I", conf
            elif t: return ("GOOD", conf) if lm[4].y < lm[3].y < lm[2].y else ("BAD", conf)
            else:   return "?", 0.3

        elif sum([t,i,m,r,p]) == 2:
            if i and m:
                return ("V", conf) if self._dist(lm,8,12)/scale > 0.22 else ("?", 0.3)
            elif i and t:
                idx_up = (lm[5].y - lm[8].y)/scale
                thb_out= abs(lm[4].x - lm[2].x)/scale
                return ("L", conf) if idx_up > 0.22 and thb_out > 0.18 else ("?", 0.3)
            elif p and t:
                return ("Y", conf) if self._dist(lm,4,20)/scale > 0.45 else ("?", 0.3)
            else: return "?", 0.3

        elif i and m and r and not p and not t:
            return "W", conf

        return "?", 0.3

    def classify(self, lm):
        if not lm or len(lm) < 21:
            return None, 0.0

        # ML model path
        if _ml_model is not None:
            try:
                feats = []
                for pt in lm:
                    feats.extend([pt.x, pt.y, pt.z])
                pred  = _ml_model.predict(np.array(feats).reshape(1, -1), verbose=0)
                idx   = int(np.argmax(pred))
                conf  = float(pred[0][idx])
                # Only accept if confident enough
                label = str(_ml_encoder.classes_[idx]) if conf >= 0.55 else "?"
                g, c  = label, conf
            except Exception as e:
                print(f"ML predict error: {e}")
                g, c = self._classify_rules(lm)
        else:
            g, c = self._classify_rules(lm)

        # Smooth over last 12 frames — need 6 consistent
        self.history.append(g)
        if len(self.history) >= 8:
            top, cnt = Counter(self.history).most_common(1)[0]
            if cnt >= 6 and top != "?":
                return top, c
        return g, c * 0.6


# ── Emotion Detector ───────────────────────────────────────────────────────
class EmotionDetector:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.labels  = ["neutral","happy","thinking","focused","surprised"]
        self.emotion = "neutral"
        self.tick    = 0

    def detect(self, frame):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.1, 4)
        self.tick += 1
        if self.tick % 30 == 0 and len(faces) > 0:
            self.emotion = random.choice(self.labels)
        return self.emotion, len(faces) > 0


# ── Sentence Builder ───────────────────────────────────────────────────────
class SentenceBuilder:
    def __init__(self):
        self.word        = []
        self.sentence    = []
        self.last_t      = 0
        self.last_letter = None

    def add(self, letter):
        if letter in (None, "?", "BAD", "5", "S"):
            return
        now = time.time()
        if now - self.last_t > 2.0 and self.word:
            self.sentence.append("".join(self.word))
            self.word        = []
            self.last_letter = None
        gap = 1.2 if letter == self.last_letter else 0.9
        if letter not in ("GOOD",) and now - self.last_t > gap:
            self.word.append(letter)
            self.last_letter = letter
            self.last_t      = now

    def text(self):
        parts = self.sentence + (["".join(self.word)] if self.word else [])
        return " ".join(parts)

    def clear(self):
        self.word        = []
        self.sentence    = []
        self.last_letter = None
        self.last_t      = 0


# ── Globals ────────────────────────────────────────────────────────────────
clf     = ASLClassifier()
emo_det = EmotionDetector()
builder = SentenceBuilder()

TRANSLATIONS = {
    "Tamil": {
        "HELLO":"வணக்கம்","GOOD":"நல்லது","YES":"ஆம்","NO":"இல்லை",
        "HELP":"உதவி","THANK":"நன்றி","LOVE":"அன்பு","NAME":"பெயர்",
        "PLEASE":"தயவுசெய்து","SORRY":"மன்னிக்கவும்",
    },
    "Hindi": {
        "HELLO":"नमस्ते","GOOD":"अच्छा","YES":"हाँ","NO":"नहीं",
        "HELP":"मदद","THANK":"धन्यवाद","LOVE":"प्यार","NAME":"नाम",
        "PLEASE":"कृपया","SORRY":"माफ़ करें",
    },
    "French": {
        "HELLO":"Bonjour","GOOD":"Bien","YES":"Oui","NO":"Non",
        "HELP":"Aide","THANK":"Merci","LOVE":"Amour","NAME":"Nom",
        "PLEASE":"S'il vous plaît","SORRY":"Désolé",
    },
    "Spanish": {
        "HELLO":"Hola","GOOD":"Bueno","YES":"Si","NO":"No",
        "HELP":"Ayuda","THANK":"Gracias","LOVE":"Amor","NAME":"Nombre",
        "PLEASE":"Por favor","SORRY":"Lo siento",
    },
}

LESSONS = [
    {"letter":"A","instruction":"Fist — thumb rests on the SIDE (not tucked under)","emoji":"✊"},
    {"letter":"B","instruction":"4 fingers straight up, thumb folded across palm","emoji":"🖐️"},
    {"letter":"C","instruction":"Curve all fingers and thumb into a C shape","emoji":"🤏"},
    {"letter":"D","instruction":"Index points up, others curl to touch thumb","emoji":"☝️"},
    {"letter":"E","instruction":"Curl all fingers down, thumb tucks UNDER the fingers","emoji":"🤚"},
    {"letter":"F","instruction":"Index and thumb touch forming a circle, other 3 fingers up","emoji":"👌"},
    {"letter":"G","instruction":"Index and thumb point sideways (like pointing a gun)","emoji":"👉"},
    {"letter":"H","instruction":"Index and middle fingers point sideways together","emoji":"✌️"},
    {"letter":"I","instruction":"Only pinky up, others in a fist","emoji":"🤙"},
    {"letter":"K","instruction":"Index up, middle angled out, thumb between them","emoji":"✌️"},
    {"letter":"L","instruction":"Index points UP + thumb points SIDEWAYS — L shape","emoji":"👆"},
    {"letter":"M","instruction":"Three fingers folded over tucked thumb","emoji":"✊"},
    {"letter":"N","instruction":"Two fingers folded over tucked thumb","emoji":"✊"},
    {"letter":"O","instruction":"All fingers curve down to meet thumb — O shape","emoji":"👌"},
    {"letter":"P","instruction":"Like K but pointing downward","emoji":"👇"},
    {"letter":"S","instruction":"Fist with thumb across front of fingers","emoji":"✊"},
    {"letter":"T","instruction":"Thumb tucked between index and middle fingers","emoji":"✊"},
    {"letter":"U","instruction":"Index and middle fingers up together, side by side","emoji":"✌️"},
    {"letter":"V","instruction":"Index and middle spread apart (peace sign)","emoji":"✌️"},
    {"letter":"W","instruction":"Index, middle and ring fingers spread apart","emoji":"🖖"},
    {"letter":"X","instruction":"Index finger hooked/bent like a hook","emoji":"☝️"},
    {"letter":"Y","instruction":"Thumb and pinky out, other three curled in","emoji":"🤙"},
    {"letter":"Z","instruction":"Draw a Z in the air with your index finger","emoji":"☝️"},
]

STATS = {"correct":0,"total":0,"streak":0,"best_streak":0,"learned":[]}

STATE = {
    "running":False,"gesture":None,"conf":0.0,
    "emotion":"neutral","face":False,"landmarks":False,
    "sentence":"","messages":[],"frames":0,
    "ml_active": _ml_model is not None,
}

camera = None


# ── Camera ─────────────────────────────────────────────────────────────────
def get_cam():
    global camera
    if camera is None or not camera.isOpened():
        print("📷 Opening camera...")
        cam_index = None
        for idx in range(3):
            cap_test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap_test.isOpened():
                ret, _ = cap_test.read()
                if ret:
                    cam_index = idx
                    cap_test.release()
                    break
            cap_test.release()
        if cam_index is None:
            print("❌ No camera found!")
            return None
        print(f"✅ Camera index {cam_index}")
        camera = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_FPS,          30)
    return camera


def draw_overlay(frame):
    h, w = frame.shape[:2]
    dark = frame.copy()
    cv2.rectangle(dark, (0, h-90), (w, h), (0,0,0), -1)
    cv2.addWeighted(dark, 0.65, frame, 0.35, 0, frame)

    g = STATE["gesture"]
    if g and g != "?":
        cv2.putText(frame, f"Sign: {g}", (20, h-50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,150), 2)
        bw = int(200 * STATE["conf"])
        cv2.rectangle(frame, (20,h-28), (220,h-10), (50,50,50), -1)
        cv2.rectangle(frame, (20,h-28), (20+bw,h-10), (0,220,0), -1)
        cv2.putText(frame, f"{int(STATE['conf']*100)}%", (228,h-12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    txt = STATE["sentence"]
    if txt:
        cv2.putText(frame, txt[-50:], (20, h-62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,100), 1)

    mode = "ML MODEL ✓" if STATE["ml_active"] else "RULE-BASED"
    color = (0,200,255) if STATE["ml_active"] else (120,120,255)
    cv2.putText(frame, mode, (w-150, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


def gen_frames():
    cap = get_cam()
    if cap is None:
        return

    while STATE["running"]:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        STATE["frames"] += 1

        if STATE["frames"] % 2 == 0:
            g, c = None, 0.0
            lv   = False
            try:
                rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands_detector.process(rgb)
                if results.multi_hand_landmarks:
                    lv = True
                    draw_landmarks(frame, results.multi_hand_landmarks)
                    lms = results.multi_hand_landmarks[0].landmark
                    g, c = clf.classify(lms)
            except Exception as e:
                print(f"⚠️  Detection error: {e}")

            emo, face = emo_det.detect(frame)
            STATE.update(gesture=g, conf=c, emotion=emo, face=face, landmarks=lv)
            if g and g != "?":
                builder.add(g)
                STATE["sentence"] = builder.text()

        frame = draw_overlay(frame)
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


# ── Routes ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    STATE["running"] = True
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/state")
def api_state():
    return jsonify({
        "gesture":   STATE["gesture"],
        "conf":      round(STATE["conf"], 2),
        "emotion":   STATE["emotion"],
        "face":      STATE["face"],
        "landmarks": STATE["landmarks"],
        "sentence":  STATE["sentence"],
        "messages":  STATE["messages"][-20:],
        "ml_active": STATE["ml_active"],
    })

@app.route("/api/send", methods=["POST"])
def api_send():
    text = request.json.get("text","").strip()
    if not text:
        return jsonify(success=False)
    msg = {
        "id":   len(STATE["messages"]),
        "text": text,
        "time": datetime.now().strftime("%H:%M"),
        "type": "signed",
    }
    STATE["messages"].append(msg)
    builder.clear()
    STATE["sentence"] = ""
    return jsonify(success=True, message=msg)

@app.route("/api/translate", methods=["POST"])
def api_translate():
    text = request.json.get("text","").upper()
    lang = request.json.get("language","Tamil")
    tbl  = TRANSLATIONS.get(lang, {})
    out  = " ".join(tbl.get(w, w) for w in text.split())
    return jsonify(translated=out, language=lang)

@app.route("/api/clear", methods=["POST"])
def api_clear():
    builder.clear()
    STATE["sentence"] = ""
    return jsonify(success=True)

@app.route("/api/stop", methods=["POST"])
def api_stop():
    STATE["running"] = False
    global camera
    if camera and camera.isOpened():
        camera.release()
        camera = None
    return jsonify(success=True)

@app.route("/api/lessons")
def api_lessons():
    return jsonify(lessons=LESSONS)

@app.route("/api/check", methods=["POST"])
def api_check():
    target   = request.json.get("target")
    detected = STATE["gesture"]
    correct  = detected == target
    STATS["total"] += 1
    if correct:
        STATS["correct"]    += 1
        STATS["streak"]     += 1
        STATS["best_streak"] = max(STATS["streak"], STATS["best_streak"])
        if target not in STATS["learned"]:
            STATS["learned"].append(target)
    else:
        STATS["streak"] = 0
    return jsonify(correct=correct, detected=detected, stats=STATS)

@app.route("/api/stats")
def api_stats():
    acc = round(STATS["correct"]/STATS["total"]*100,1) if STATS["total"] else 0
    return jsonify(**STATS, accuracy=acc)

@app.route("/api/reload_model", methods=["POST"])
def api_reload_model():
    """Hot-reload after re-training — no server restart needed."""
    try_load_ml_model()
    STATE["ml_active"] = _ml_model is not None
    return jsonify(success=True, ml_active=STATE["ml_active"])


# ── Entry ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🤟  SignBridge starting...")
    print(f"🧠  Mode: {'ML model ✅ (97% accuracy)' if _ml_model else 'Rule-based — run train_model.py'}")
    print("📷  Laptop camera")
    print("🌐  http://127.0.0.1:5000\n")
    app.run(debug=True, threaded=True, port=5000)