"""
Sign Language Recognition System — MediaPipe Tasks API + Random Forest
Compatible with mediapipe >= 0.10.0
"""

import cv2, mediapipe as mp, numpy as np, pickle, os, json, time
from collections import deque, Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings; warnings.filterwarnings('ignore')

SIGNS = [
    "HELLO","THANK YOU","PLEASE","SORRY","YES","NO","HELP","STOP","WAIT","GO",
    "WATER","FOOD","HUNGRY","DRINK","HOME","SCHOOL","WORK",
    "WHAT","WHERE","WHO","WHY","HOW",
    "MOTHER","FATHER","FRIEND","TEACHER",
    "COME","LEAVE","OPEN","CLOSE","GIVE","TAKE"
]

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data",   "training_data.json")
HAND_MODEL = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
POSE_MODEL = os.path.join(BASE_DIR, "models", "pose_landmarker.task")

class LandmarkExtractor:
    def __init__(self):
        self._ts = 0
        self.hand_lmk = None
        self.pose_lmk = None
        self._init()

    def _init(self):
        from mediapipe.tasks.python import vision as V, BaseOptions as BO
        if os.path.exists(HAND_MODEL):
            opts = V.HandLandmarkerOptions(
                base_options=BO(model_asset_path=HAND_MODEL),
                running_mode=V.RunningMode.VIDEO,
                num_hands=2, min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
            self.hand_lmk = V.HandLandmarker.create_from_options(opts)
            print("[OK] Hand landmarker loaded")
        else:
            print(f"[WARN] Put hand_landmarker.task in: {HAND_MODEL}")
        if os.path.exists(POSE_MODEL):
            opts = V.PoseLandmarkerOptions(
                base_options=BO(model_asset_path=POSE_MODEL),
                running_mode=V.RunningMode.VIDEO,
                min_pose_detection_confidence=0.5,
                min_pose_presence_confidence=0.5, min_tracking_confidence=0.5)
            self.pose_lmk = V.PoseLandmarker.create_from_options(opts)
            print("[OK] Pose landmarker loaded")
        else:
            print(f"[WARN] Put pose_landmarker.task in: {POSE_MODEL}")

    def extract(self, frame):
        self._ts += 33
        annotated = frame.copy()
        h, w = frame.shape[:2]
        features = []
        hand_ok = False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Hands
        all_hands = []
        if self.hand_lmk:
            res = self.hand_lmk.detect_for_video(mp_img, self._ts)
            if res.hand_landmarks:
                hand_ok = True
                for hlm in res.hand_landmarks:
                    pts = np.array([[l.x, l.y, l.z] for l in hlm])
                    pts -= pts[0]; sc = np.max(np.abs(pts)) + 1e-9; pts /= sc
                    all_hands.append(pts.flatten())
                    for l in hlm:
                        cv2.circle(annotated, (int(l.x*w), int(l.y*h)), 4, (0,220,255), -1)
        while len(all_hands) < 2: all_hands.append(np.zeros(63))
        features.extend(all_hands[0]); features.extend(all_hands[1])

        # Pose (12 upper body)
        UPPER = [11,12,13,14,15,16,23,24,0,1,2,4]
        if self.pose_lmk:
            res = self.pose_lmk.detect_for_video(mp_img, self._ts)
            if res.pose_landmarks:
                lms = res.pose_landmarks[0]
                for idx in UPPER:
                    l = lms[idx]; features.extend([l.x, l.y, l.z])
                    cv2.circle(annotated, (int(l.x*w), int(l.y*h)), 5, (255,120,0), -1)
            else: features.extend(np.zeros(36))
        else: features.extend(np.zeros(36))

        return np.array(features, dtype=np.float32), annotated, hand_ok

    def close(self):
        if self.hand_lmk: self.hand_lmk.close()
        if self.pose_lmk: self.pose_lmk.close()


def load_data():
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH) as f: return json.load(f)
    return {"samples": [], "labels": []}

def save_data(data):
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, 'w') as f: json.dump(data, f)


class DataCollector:
    def __init__(self):
        self.ext = LandmarkExtractor()
        self.data = load_data()

    def collect_sign(self, sign, n=80, cd=3):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        collected = 0; phase = "CD"; t0 = time.time()
        print(f"\n▶ Recording: {sign}")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            feats, ann, ok = self.ext.extract(frame)
            el = time.time() - t0
            if phase == "CD":
                rem = max(0, cd - int(el))
                cv2.putText(ann, f"GET READY: {sign}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,200,255), 3)
                cv2.putText(ann, str(rem+1), (290,260), cv2.FONT_HERSHEY_SIMPLEX, 5, (0,255,0), 8)
                if el >= cd: phase = "REC"; t0 = time.time()
            elif phase == "REC":
                if ok and collected < n:
                    self.data["samples"].append(feats.tolist()); self.data["labels"].append(sign); collected += 1
                bar = int((collected/n)*400)
                cv2.rectangle(ann, (20,440), (20+bar,465), (0,220,80), -1)
                cv2.putText(ann, f"RECORDING: {sign}  {collected}/{n}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,80), 2)
                if collected >= n: phase = "DONE"
            else:
                cv2.putText(ann, f"DONE! Press any key", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 3)
            cv2.imshow("Collect", ann)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q') or (phase=="DONE" and k != 255): break
        cap.release(); cv2.destroyAllWindows()
        save_data(self.data); print(f"[SAVED] {collected} samples for {sign}")
        return collected

    def stats(self):
        counts = Counter(self.data.get("labels", []))
        return {s: counts.get(s,0) for s in SIGNS}


def train_model():
    data = load_data()
    if len(data["labels"]) < 20: return {"success": False, "error": "Need more data"}
    X = np.array(data["samples"]); y = np.array(data["labels"])
    le = LabelEncoder(); ye = le.fit_transform(y)
    Xtr, Xte, ytr, yte = train_test_split(X, ye, test_size=0.2, random_state=42, stratify=ye)
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f: pickle.dump({"model":clf,"encoder":le,"accuracy":float(acc)}, f)
    print(f"[TRAINED] Accuracy={acc*100:.1f}%, classes={len(le.classes_)}")
    return {"success": True, "accuracy": round(acc*100,1), "classes": len(le.classes_)}

def load_model():
    if not os.path.exists(MODEL_PATH): return None, None
    with open(MODEL_PATH,'rb') as f: s = pickle.load(f)
    return s["model"], s["encoder"]


class RealtimeRecognizer:
    def __init__(self):
        self.ext = LandmarkExtractor()
        self.model, self.enc = load_model()
        if self.model: print(f"[LOADED] {len(self.enc.classes_)} classes")
        self.buf = deque(maxlen=12); self.sentence = []; self.last = None; self.hold = 0

    def predict(self, feats):
        if not self.model: return None, 0.0
        p = self.model.predict_proba([feats])[0]; i = np.argmax(p); c = float(p[i])
        return (self.enc.classes_[i], c) if c >= 0.55 else (None, c)

    def smooth(self, pred):
        if pred: self.buf.append(pred)
        if len(self.buf) < 8: return None
        top, cnt = Counter(self.buf).most_common(1)[0]
        return top if cnt >= 8 else None

    def run(self):
        if not self.model: print("Train first!"); return
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        fps_buf = deque(maxlen=30); pt = time.time()
        print("[LIVE] 'c'=clear 'q'=quit")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1); h, w = frame.shape[:2]
            feats, ann, ok = self.ext.extract(frame)
            now = time.time(); fps_buf.append(1/(max(now-pt,1e-9))); pt = now
            fps = np.mean(fps_buf)
            cur, conf = self.predict(feats) if ok else (None, 0.0)
            sign = self.smooth(cur)
            if sign == self.last: self.hold += 1
            else: self.last = sign; self.hold = 1
            if self.hold == 20 and sign:
                self.sentence.append(sign)
                if len(self.sentence) > 12: self.sentence.pop(0)
            cv2.rectangle(ann,(0,0),(w,70),(15,15,30),-1)
            cv2.putText(ann,"SIGN LANGUAGE INTERPRETER",(20,46),cv2.FONT_HERSHEY_SIMPLEX,1.0,(100,220,255),2)
            cv2.putText(ann,f"FPS:{fps:.0f}",(w-110,46),cv2.FONT_HERSHEY_SIMPLEX,0.7,(150,150,150),2)
            if sign:
                cv2.rectangle(ann,(0,h-185),(w,h-120),(10,10,20),-1)
                cv2.putText(ann,sign,(w//2-len(sign)*20,h-128),cv2.FONT_HERSHEY_SIMPLEX,2.0,(0,200,80),4)
            elif not ok:
                cv2.putText(ann,"Show hands to camera",(w//2-200,h-148),cv2.FONT_HERSHEY_SIMPLEX,0.9,(100,100,120),2)
            cv2.rectangle(ann,(0,h-100),(w,h),(20,10,30),-1)
            sent = " → ".join(self.sentence) if self.sentence else "(sentence here)"
            cv2.putText(ann,"SENTENCE:",(20,h-68),cv2.FONT_HERSHEY_SIMPLEX,0.6,(180,100,255),2)
            cv2.putText(ann,sent,(140,h-62),cv2.FONT_HERSHEY_SIMPLEX,0.85,(255,255,200),2)
            cv2.putText(ann,"'c'=clear  'q'=quit",(20,h-30),cv2.FONT_HERSHEY_SIMPLEX,0.5,(100,100,100),1)
            cv2.imshow("Sign Language Interpreter", ann)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'): break
            if k == ord('c'): self.sentence.clear(); self.buf.clear(); print("[CLEARED]")
        cap.release(); cv2.destroyAllWindows(); self.ext.close()


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "collect":
        c = DataCollector()
        s = c.stats()
        print("\n── SIGNS ──")
        for sg in SIGNS:
            cnt = s.get(sg, 0)
            print(f"  {'✓' if cnt>=60 else '○'} {sg:<15} {'█'*(cnt//5)} ({cnt})")
        print("\nSign name or 'all': ", end=""); inp = input().strip().upper()
        for sg in (SIGNS if inp=="ALL" else [inp]):
            if sg in SIGNS: c.collect_sign(sg)
            else: print(f"Unknown: {sg}")
    elif cmd == "train":
        if not os.path.exists(DATA_PATH): print("No data!")
        else: train_model()
    elif cmd == "run":
        RealtimeRecognizer().run()
    elif cmd == "stats":
        from collections import Counter
        d = load_data(); counts = Counter(d.get("labels",[]))
        total = sum(counts.values())
        print(f"\n{'='*42}\n  DATASET: {total} samples\n{'='*42}")
        for sg in SIGNS:
            cnt = counts.get(sg,0)
            print(f"  {'✓' if cnt>=60 else '~' if cnt>0 else '✗'} {sg:<15} {'█'*min(cnt//4,20):20} {cnt}")
    else:
        print("Usage: python sign_recognizer.py [collect|train|run|stats]")
