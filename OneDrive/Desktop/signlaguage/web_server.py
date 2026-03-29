#!/usr/bin/env python3
"""
SignSpeak — Enhanced Web Server
Features:
  - Fixed: Model persistence across requests (no more forgetting trained signs)
  - Fixed: Prediction smoothing buffer survives page refresh
  - NEW: NLP sentence correction (grammatically proper English)
  - NEW: Translation to major Indian languages
  - NEW: Text-to-Speech output
Run: python web_server.py
Open: http://localhost:5000
"""

import os, json, time, pickle, threading, base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np

try:
    import mediapipe as mp
    import cv2
    MEDIAPIPE_OK = True
except ImportError:
    MEDIAPIPE_OK = False

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.json")
MODEL_PATH = os.path.join(BASE_DIR, "models", "sign_model.pkl")

SIGNS = [
    "HELLO","THANK YOU","PLEASE","SORRY","YES","NO","HELP","STOP","WAIT","GO",
    "WATER","FOOD","HUNGRY","DRINK","HOME","SCHOOL","WORK",
    "WHAT","WHERE","WHO","WHY","HOW",
    "MOTHER","FATHER","FRIEND","TEACHER",
    "COME","LEAVE","OPEN","CLOSE","GIVE","TAKE"
]

def load_data():
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH) as f: return json.load(f)
    return {"samples": [], "labels": []}

def save_data(data):
    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, 'w') as f: json.dump(data, f)

def get_stats():
    data = load_data()
    from collections import Counter
    counts = Counter(data.get("labels", []))
    return {s: counts.get(s, 0) for s in SIGNS}

def train_model_fn():
    data = load_data()
    if len(data["labels"]) < 20:
        return {"success": False, "error": "Not enough training data (need 20+ samples)"}
    X = np.array(data["samples"])
    y = np.array(data["labels"])
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1, class_weight='balanced')
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({"model": clf, "encoder": le, "accuracy": float(acc),
                     "classes": le.classes_.tolist(), "n_samples": len(X)}, f)
    # Force global reload
    global _model, _encoder
    _model, _encoder = clf, le
    return {"success": True, "accuracy": round(acc * 100, 1), "classes": len(le.classes_)}

def load_model():
    if not os.path.exists(MODEL_PATH): return None, None
    with open(MODEL_PATH, 'rb') as f: saved = pickle.load(f)
    return saved["model"], saved["encoder"]

# ──────────────────────────────────────────────────────────
# GLOBAL MODEL STATE — loaded once at startup, never reset
# ──────────────────────────────────────────────────────────
_model, _encoder = load_model()
_model_lock = threading.Lock()
print(f"[STARTUP] Model loaded: {_model is not None}")
if _model is not None:
    print(f"[STARTUP] Classes: {_encoder.classes_.tolist()}")

# Persistent prediction buffer (survives individual requests, resets only on clear)
_pred_buffer = []
_PRED_BUFFER_LEN = 15
_pred_lock = threading.Lock()

def ensure_model():
    global _model, _encoder
    if _model is None:
        with _model_lock:
            _model, _encoder = load_model()
    return _model is not None

def predict_sign(features):
    global _pred_buffer
    if not ensure_model(): return None, 0.0
    try:
        proba = _model.predict_proba([features])[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        label = _encoder.classes_[idx]

        if conf < 0.50:
            return None, conf

        with _pred_lock:
            _pred_buffer.append(label)
            if len(_pred_buffer) > _PRED_BUFFER_LEN:
                _pred_buffer.pop(0)
            buf = list(_pred_buffer)

        if len(buf) < 6:
            return None, conf

        from collections import Counter
        top, cnt = Counter(buf).most_common(1)[0]
        # Require 40% agreement in buffer
        return (top, conf) if cnt >= max(4, len(buf) * 0.4) else (None, conf)
    except Exception as e:
        return None, 0.0

# ──────────────────────────────────────────────────────────
# MEDIAPIPE EXTRACTOR — singleton
# ──────────────────────────────────────────────────────────
_extractor = None
_extractor_lock = threading.Lock()

def get_extractor():
    global _extractor
    if _extractor is None and MEDIAPIPE_OK:
        with _extractor_lock:
            if _extractor is None:
                try:
                    import sys
                    sys.path.insert(0, BASE_DIR)
                    from sign_recognizer import LandmarkExtractor
                    _extractor = LandmarkExtractor()
                    print("[STARTUP] LandmarkExtractor initialized")
                except Exception as e:
                    print(f"[WARN] Extractor init failed: {e}")
    return _extractor

def process_frame_b64(data_url):
    try:
        _, b64 = data_url.split(',', 1)
        img_bytes = base64.b64decode(b64)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None: return None, False
        ext = get_extractor()
        if ext is None: return None, False
        features, _, hand_ok = ext.extract(frame)
        return features, hand_ok
    except Exception as e:
        return None, False

# ──────────────────────────────────────────────────────────
# COLLECT STATE
# ──────────────────────────────────────────────────────────
_collect_data = None
_collect_lock = threading.Lock()

def get_collect_data():
    global _collect_data
    if _collect_data is None:
        _collect_data = load_data()
    return _collect_data

# ──────────────────────────────────────────────────────────
# NLP — sentence correction via Claude API
# ──────────────────────────────────────────────────────────
def correct_sentence_with_nlp(raw_signs):
    """
    Convert a list of raw sign words into a grammatically correct English sentence
    using the Anthropic API.
    """
    import urllib.request
    raw = ' '.join(raw_signs)
    prompt = f"""You are a sign language interpreter assistant. Convert this sequence of sign language words into a natural, grammatically correct English sentence. Keep the meaning intact but fix grammar, add articles/prepositions, and make it sound fluent.

Sign words: {raw}

Rules:
- Output ONLY the corrected sentence, nothing else
- Keep it concise and natural
- If the input is already a good sentence, return it as-is
- Common sign patterns: "HUNGRY FOOD WANT" → "I am hungry and want food"

Corrected sentence:"""

    try:
        payload = json.dumps({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 200,
            "messages": [{"role": "user", "content": prompt}]
        }).encode()

        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            text_blocks = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
            corrected = " ".join(text_blocks).strip()
            return corrected if corrected else raw
    except Exception as e:
        print(f"[NLP] Error: {e}")
        return raw  # fallback to raw

# ──────────────────────────────────────────────────────────
# TRANSLATION via LibreTranslate (free, no key needed for most)
# Falls back to a simple rule-based approach if unavailable
# ──────────────────────────────────────────────────────────
LANGUAGE_CODES = {
    "Telugu": "te",
    "Hindi": "hi",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Odia": "or",
    "Urdu": "ur",
}

def translate_text(text, target_lang_code):
    """Translate English text to target language using MyMemory free API."""
    import urllib.request, urllib.parse
    try:
        lang_pair = f"en|{target_lang_code}"
        params = urllib.parse.urlencode({"q": text, "langpair": lang_pair})
        url = f"https://api.mymemory.translated.net/get?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "SignSpeak/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
            translated = data.get("responseData", {}).get("translatedText", "")
            if translated and translated.upper() != text.upper():
                return {"success": True, "translated": translated}
            return {"success": False, "error": "Translation returned same text"}
    except Exception as e:
        return {"success": False, "error": str(e)}

# ──────────────────────────────────────────────────────────
# HTML PAGE
# ──────────────────────────────────────────────────────────
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SignSpeak — Real-Time Sign Language Interpreter</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Outfit:wght@300;400;600;800;900&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #030508;
    --surface: #0a0e18;
    --surface2: #111827;
    --surface3: #1a2235;
    --accent: #3bf0c4;
    --accent2: #6c2bd9;
    --accent3: #f59e0b;
    --red: #f43f5e;
    --blue: #38bdf8;
    --text: #e8edf5;
    --muted: #4b5a72;
    --border: rgba(59,240,196,0.10);
    --border2: rgba(255,255,255,0.06);
    --glow-green: 0 0 24px rgba(59,240,196,0.3);
    --glow-purple: 0 0 24px rgba(108,43,217,0.4);
    --r: 14px;
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Outfit', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    overflow-x: hidden;
  }

  body::after {
    content: '';
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
      radial-gradient(ellipse 80% 60% at 10% 0%, rgba(108,43,217,0.12) 0%, transparent 55%),
      radial-gradient(ellipse 60% 50% at 90% 100%, rgba(59,240,196,0.07) 0%, transparent 50%);
  }

  .wrap { max-width: 1440px; margin: 0 auto; padding: 0 28px; position: relative; z-index: 1; }

  /* ── HEADER ── */
  header {
    padding: 20px 0 18px;
    display: flex; align-items: center; justify-content: space-between;
    border-bottom: 1px solid var(--border2);
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .brand-mark {
    width: 46px; height: 46px; border-radius: 13px;
    background: linear-gradient(135deg, var(--accent2) 0%, var(--accent) 100%);
    display: grid; place-items: center; font-size: 22px;
    box-shadow: var(--glow-purple);
  }
  .brand-name { font-size: 1.7rem; font-weight: 900; letter-spacing: -1px; }
  .brand-name em { color: var(--accent); font-style: normal; }
  .brand-tag { font-size: 0.65rem; color: var(--muted); font-family: 'DM Mono'; letter-spacing: 2px; text-transform: uppercase; margin-top: 2px; }

  .header-pills { display: flex; gap: 8px; align-items: center; }
  .pill {
    display: flex; align-items: center; gap: 7px;
    padding: 7px 14px; border-radius: 100px;
    background: var(--surface2); border: 1px solid var(--border2);
    font-size: 0.75rem; color: var(--muted); font-family: 'DM Mono';
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); flex-shrink: 0; }
  .dot.on { background: var(--accent); box-shadow: 0 0 8px var(--accent); animation: blink 2s infinite; }
  .dot.warn { background: var(--accent3); }
  @keyframes blink { 0%,100%{opacity:1} 50%{opacity:.4} }

  /* ── TABS ── */
  nav {
    display: flex; gap: 2px; padding-top: 24px;
    border-bottom: 1px solid var(--border2);
  }
  .ntab {
    padding: 10px 22px; cursor: pointer; font-size: 0.85rem; font-weight: 600;
    color: var(--muted); border-radius: 10px 10px 0 0;
    border: 1px solid transparent; border-bottom: none;
    transition: all .18s; letter-spacing: .3px; user-select: none;
  }
  .ntab:hover { color: var(--text); }
  .ntab.active { color: var(--accent); background: var(--surface); border-color: var(--border2); }

  .pane { display: none; }
  .pane.active { display: block; }

  .panel {
    background: var(--surface);
    border: 1px solid var(--border2); border-top: none;
    border-radius: 0 16px 16px 16px;
    padding: 28px;
  }

  /* ── LAYOUT GRIDS ── */
  .live-grid { display: grid; grid-template-columns: 1fr 360px; gap: 22px; }
  .collect-grid { display: grid; grid-template-columns: 280px 1fr; gap: 22px; }

  /* ── VIDEO ── */
  .vid-wrap {
    position: relative; border-radius: var(--r); overflow: hidden;
    background: #000; aspect-ratio: 16/9;
    border: 1px solid var(--border); box-shadow: var(--glow-green);
  }
  video { width: 100%; height: 100%; object-fit: cover; display: block; transform: scaleX(-1); }
  canvas { position: absolute; inset: 0; width: 100%; height: 100%; transform: scaleX(-1); pointer-events: none; }

  .vid-top {
    position: absolute; top: 0; left: 0; right: 0; height: 56px; z-index: 2;
    background: linear-gradient(to bottom, rgba(3,5,8,.8) 0%, transparent 100%);
    display: flex; align-items: center; padding: 0 16px; gap: 10px;
  }
  .rec-badge {
    display: none; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 100px;
    background: rgba(244,63,94,.85); font-size: .72rem; font-weight: 700; letter-spacing: 1px; color: #fff;
  }
  .rec-badge.show { display: flex; }
  .rec-badge::before { content:''; width:7px; height:7px; border-radius:50%; background:#fff; animation: blink .8s infinite; }

  .vid-bottom {
    position: absolute; bottom: 0; left: 0; right: 0; z-index: 2;
    background: linear-gradient(to top, rgba(3,5,8,.9) 0%, transparent 60%);
  }
  .sign-pop {
    text-align: center; padding: 8px 0 56px;
    font-size: 3.2rem; font-weight: 900; color: #fff; letter-spacing: 3px;
    text-shadow: 0 0 40px var(--accent);
    opacity: 0; transform: translateY(8px); transition: all .2s;
  }
  .sign-pop.show { opacity: 1; transform: translateY(0); }

  .sent-strip {
    position: absolute; bottom: 0; left: 0; right: 0;
    padding: 10px 18px; display: flex; align-items: center; gap: 10px;
    background: rgba(10,14,24,.95); border-top: 1px solid var(--border2);
  }
  .sent-label { font-size: .62rem; color: var(--accent2); letter-spacing: 2px; font-family:'DM Mono'; white-space:nowrap; text-transform:uppercase; }
  .sent-words { flex:1; font-size:.95rem; font-weight:600; color: var(--text); }

  .nocam {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 10px; color: var(--muted);
    z-index: 3; background: var(--surface);
  }
  .nocam-icon { font-size: 3rem; opacity: .3; }

  /* ── CARDS ── */
  .card { background: var(--surface2); border: 1px solid var(--border2); border-radius: var(--r); padding: 20px; }
  .card + .card { margin-top: 14px; }
  .card-title { font-size: .65rem; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); font-family:'DM Mono'; margin-bottom: 14px; }

  /* ── BUTTONS ── */
  .btn {
    padding: 12px 20px; border-radius: 10px; cursor: pointer; font-family:'Outfit';
    font-size: .9rem; font-weight: 700; border: none; transition: all .18s;
    display: inline-flex; align-items: center; gap: 7px; letter-spacing: .2px;
  }
  .btn:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.1); }
  .btn:disabled { opacity: .35; cursor: not-allowed; }
  .btn-full { width: 100%; justify-content: center; }
  .btn-primary { background: linear-gradient(135deg, var(--accent2), #4f46e5); color: #fff; }
  .btn-green   { background: linear-gradient(135deg, #059669, #10b981); color: #fff; }
  .btn-red     { background: linear-gradient(135deg, #be123c, var(--red)); color: #fff; }
  .btn-ghost   { background: var(--surface3); border: 1px solid var(--border2); color: var(--text); }
  .btn-accent  { background: linear-gradient(135deg, #0d9488, var(--accent)); color: #000; }

  .btn-row { display: flex; gap: 10px; }
  .btn-row .btn { flex: 1; }

  /* ── SIGNS LIST (collect tab) ── */
  .signs-scroll { max-height: 640px; overflow-y: auto; scrollbar-width: thin; scrollbar-color: var(--muted) transparent; }
  .cat-head { font-size: .6rem; letter-spacing: 2px; color: var(--accent2); font-family:'DM Mono'; padding: 10px 6px 4px; text-transform: uppercase; }
  .srow {
    display: flex; align-items: center; gap: 9px; padding: 7px 10px;
    border-radius: 8px; cursor: pointer; border: 1px solid transparent; transition: all .14s;
  }
  .srow:hover { background: var(--surface3); }
  .srow.sel { background: rgba(59,240,196,.08); border-color: var(--accent); }
  .srow-name { font-size: .88rem; font-weight: 600; flex: 1; }
  .srow-cnt { font-size: .68rem; font-family:'DM Mono'; color: var(--muted); }
  .srow-tick { font-size: .8rem; }

  /* ── PROGRESS RING ── */
  .ring-wrap { position:relative; width:72px; height:72px; display:none; }
  .ring-wrap svg { transform:rotate(-90deg); }
  .ring-track { fill:none; stroke:rgba(255,255,255,.08); stroke-width:6; }
  .ring-fill  { fill:none; stroke:var(--accent); stroke-width:6; stroke-linecap:round; transition:stroke-dashoffset .1s; }
  .ring-num { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-size:.9rem; font-weight:700; font-family:'DM Mono'; }

  /* ── TRAIN TAB ── */
  .stats-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:22px; }
  .stat-box { background:var(--surface2); border:1px solid var(--border2); border-radius:12px; padding:18px; text-align:center; }
  .stat-n { font-size:2rem; font-weight:900; color:var(--accent); font-family:'DM Mono'; }
  .stat-l { font-size:.65rem; color:var(--muted); letter-spacing:1px; margin-top:3px; }

  .pgrid { display:grid; grid-template-columns:repeat(3,1fr); gap:7px; }
  .prow { display:flex; align-items:center; gap:7px; }
  .pname { font-size:.68rem; width:76px; }
  .pbg { flex:1; height:4px; background:rgba(255,255,255,.05); border-radius:2px; }
  .pfill { height:4px; border-radius:2px; background:var(--accent); transition:width .4s; }
  .pcnt { font-size:.62rem; font-family:'DM Mono'; color:var(--muted); width:28px; text-align:right; }

  .log-box {
    background:#000; border:1px solid var(--border2); border-radius:10px;
    padding:14px; font-family:'DM Mono'; font-size:.73rem; color:#4ade80;
    min-height:110px; max-height:180px; overflow-y:auto; white-space:pre-wrap; margin-top:14px;
  }

  /* ── SENTENCE + NLP PANEL ── */
  .sentence-panel {
    background: var(--surface2); border: 1px solid var(--border2); border-radius: var(--r);
    padding: 22px; margin-top: 14px;
  }
  .sp-title { font-size: .65rem; letter-spacing: 2px; text-transform: uppercase; color: var(--muted); font-family:'DM Mono'; margin-bottom: 12px; }
  .sp-raw { font-size: .85rem; color: var(--muted); font-family:'DM Mono'; min-height: 28px; margin-bottom: 10px; }
  .sp-nlp {
    font-size: 1.25rem; font-weight: 700; color: var(--accent);
    min-height: 36px; margin-bottom: 14px; line-height: 1.4;
  }
  .sp-translated {
    font-size: 1.1rem; font-weight: 600; color: var(--accent3);
    min-height: 36px; margin-bottom: 16px; line-height: 1.5;
  }
  .sp-actions { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }

  /* Language selector */
  .lang-select {
    background: var(--surface3); border: 1px solid var(--border2); color: var(--text);
    padding: 10px 14px; border-radius: 8px; font-family:'Outfit'; font-size: .88rem;
    cursor: pointer; outline: none;
  }
  .lang-select option { background: var(--surface2); }

  /* Sign history chips */
  .chip-wrap { display:flex; flex-wrap:wrap; gap:6px; min-height:36px; }
  .chip {
    padding: 3px 11px; border-radius:100px; font-size:.73rem; font-weight:600;
    background: linear-gradient(135deg, rgba(108,43,217,.3), rgba(59,240,196,.15));
    border: 1px solid var(--border); animation: pop .18s ease-out;
  }
  @keyframes pop { from{transform:scale(.6);opacity:0} to{transform:scale(1);opacity:1} }

  /* Confidence bar */
  .conf-wrap { width:180px; height:5px; background:rgba(255,255,255,.08); border-radius:3px; margin:6px auto 0; }
  .conf-fill { height:5px; border-radius:3px; background:var(--accent); transition:width .2s; }

  /* Record countdown overlay */
  .rec-overlay { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; pointer-events:none; z-index:10; }
  .cd-num { font-size:8rem; font-weight:900; color:var(--accent); text-shadow:0 0 60px var(--accent); display:none; font-family:'DM Mono'; }

  /* Toast */
  #toast {
    position:fixed; bottom:28px; right:28px; z-index:9999;
    padding:13px 22px; border-radius:12px; font-weight:600; font-size:.88rem;
    background:var(--surface2); border:1px solid var(--border2);
    transform:translateY(70px); opacity:0; transition:all .25s; max-width:300px;
  }
  #toast.show { transform:translateY(0); opacity:1; }
  #toast.ok  { border-color:#10b981; color:#10b981; }
  #toast.err { border-color:var(--red); color:var(--red); }
  #toast.inf { border-color:var(--accent); color:var(--accent); }

  /* Spinner */
  .spin {
    display:inline-block; width:14px; height:14px; border:2px solid rgba(255,255,255,.2);
    border-top-color:#fff; border-radius:50%; animation:spin .6s linear infinite;
  }
  @keyframes spin { to{transform:rotate(360deg)} }

  /* TTS button */
  .tts-btn {
    padding: 10px 16px; border-radius: 8px; cursor: pointer;
    background: var(--surface3); border: 1px solid var(--border2);
    color: var(--text); font-family:'Outfit'; font-size:.85rem; font-weight:600;
    transition: all .18s; display:inline-flex; align-items:center; gap:6px;
  }
  .tts-btn:hover { border-color:var(--accent3); color:var(--accent3); }

  @media(max-width:900px) {
    .live-grid,.collect-grid { grid-template-columns:1fr; }
    .pgrid { grid-template-columns:repeat(2,1fr); }
  }
</style>
</head>
<body>
<div class="wrap">

  <header>
    <div class="brand">
      <div class="brand-mark">🤟</div>
      <div>
        <div class="brand-name">Sign<em>Speak</em></div>
        <div class="brand-tag">Real-Time ASL Interpreter & Translator</div>
      </div>
    </div>
    <div class="header-pills">
      <div class="pill"><div class="dot" id="modelDot"></div><span id="modelPillText">Checking...</span></div>
      <div class="pill"><div class="dot" id="camDot"></div><span id="camPillText">Camera off</span></div>
    </div>
  </header>

  <nav>
    <div class="ntab active" onclick="goTab('live')">🔴 Live Interpreter</div>
    <div class="ntab" onclick="goTab('collect')">📹 Collect Data</div>
    <div class="ntab" onclick="goTab('train')">🧠 Train Model</div>
  </nav>

  <!-- ═══════════ LIVE TAB ═══════════ -->
  <div class="pane active panel" id="pane-live">
    <div class="live-grid">
      <div>
        <div class="vid-wrap" id="liveWrap">
          <video id="liveVid" autoplay playsinline muted></video>
          <canvas id="liveCvs"></canvas>
          <div class="vid-top">
            <div class="rec-badge" id="liveRec">LIVE</div>
          </div>
          <div class="vid-bottom">
            <div class="sign-pop" id="signPop"></div>
            <div class="sent-strip">
              <div class="sent-label">Raw Signs</div>
              <div class="sent-words" id="rawSignsDisplay">—</div>
            </div>
          </div>
          <div class="nocam" id="liveNocam">
            <div class="nocam-icon">📷</div>
            <div style="color:var(--muted);font-size:.9rem">Start camera to begin signing</div>
          </div>
        </div>

        <!-- Sentence + NLP + Translation Panel -->
        <div class="sentence-panel">
          <div class="sp-title">Sentence Processing</div>
          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
            <span style="font-size:.65rem;color:var(--muted);font-family:'DM Mono';letter-spacing:2px;text-transform:uppercase;">Raw Signs</span>
          </div>
          <div class="sp-raw" id="spRaw">—</div>

          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
            <span style="font-size:.65rem;color:var(--muted);font-family:'DM Mono';letter-spacing:2px;text-transform:uppercase;">✨ NLP Corrected</span>
            <button class="btn btn-ghost" style="padding:4px 10px;font-size:.72rem;" onclick="runNLP()">Correct Sentence</button>
          </div>
          <div class="sp-nlp" id="spNlp">—</div>

          <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
            <span style="font-size:.65rem;color:var(--muted);font-family:'DM Mono';letter-spacing:2px;text-transform:uppercase;">🌐 Translation</span>
          </div>
          <div class="sp-translated" id="spTranslated">—</div>

          <div class="sp-actions">
            <select class="lang-select" id="langSelect">
              <option value="">Select Language</option>
              <option value="te">Telugu</option>
              <option value="hi">Hindi</option>
              <option value="ta">Tamil</option>
              <option value="kn">Kannada</option>
              <option value="ml">Malayalam</option>
              <option value="mr">Marathi</option>
              <option value="bn">Bengali</option>
              <option value="gu">Gujarati</option>
              <option value="pa">Punjabi</option>
              <option value="ur">Urdu</option>
            </select>
            <button class="btn btn-accent" onclick="runTranslate()">Translate →</button>
            <button class="tts-btn" onclick="speakText('english')" title="Speak English">🔊 English</button>
            <button class="tts-btn" onclick="speakText('translated')" title="Speak translation">🔊 Translation</button>
            <button class="btn btn-ghost" onclick="clearAll()">🗑 Clear</button>
          </div>
        </div>
      </div>

      <div>
        <div class="card">
          <div class="card-title">Camera</div>
          <button class="btn btn-primary btn-full" id="liveStartBtn" onclick="startLive()">▶ Start Camera</button>
          <button class="btn btn-red btn-full" id="liveStopBtn" onclick="stopLive()" style="display:none">⏹ Stop Camera</button>
        </div>

        <div class="card">
          <div class="card-title">Model Status</div>
          <div id="modelCard" style="font-size:.85rem;color:var(--muted)">Checking...</div>
        </div>

        <div class="card">
          <div class="card-title">Detected Signs</div>
          <div class="chip-wrap" id="chipWrap"></div>
        </div>

        <div class="card" style="margin-top:14px">
          <div class="card-title">Quick Guide</div>
          <p style="font-size:.78rem;color:var(--muted);line-height:1.8">
            1. Train the model in <b style="color:var(--text)">Collect Data</b><br>
            2. Train classifier in <b style="color:var(--text)">Train Model</b><br>
            3. Start camera &amp; sign away!<br>
            4. Click <b style="color:var(--accent)">Correct Sentence</b> for NLP<br>
            5. Select language &amp; translate 🌐<br>
            6. Press 🔊 to hear the output<br><br>
            <span style="color:var(--muted)">Signs held ~0.7s auto-add to sentence.</span>
          </p>
        </div>
      </div>
    </div>
  </div>

  <!-- ═══════════ COLLECT TAB ═══════════ -->
  <div class="pane panel" id="pane-collect">
    <div class="collect-grid">
      <div>
        <div class="card-title" style="margin-bottom:10px">SELECT SIGN</div>
        <div class="signs-scroll" id="signsList"></div>
      </div>

      <div>
        <div class="vid-wrap" style="margin-bottom:16px">
          <video id="trainVid" autoplay playsinline muted></video>
          <canvas id="trainCvs"></canvas>
          <div class="rec-overlay">
            <div class="cd-num" id="cdNum"></div>
            <div class="ring-wrap" id="ringWrap">
              <svg width="72" height="72" viewBox="0 0 72 72">
                <circle class="ring-track" cx="36" cy="36" r="30"/>
                <circle class="ring-fill" id="ringFill" cx="36" cy="36" r="30"
                  stroke-dasharray="188.5" stroke-dashoffset="188.5"/>
              </svg>
              <div class="ring-num" id="ringNum">0</div>
            </div>
            <div class="rec-badge" id="trainRec" style="margin-top:10px"></div>
          </div>
          <div class="nocam" id="trainNocam">
            <div class="nocam-icon">📷</div>
            <div style="color:var(--muted);font-size:.9rem">Select a sign to start camera</div>
          </div>
        </div>

        <div class="card" id="signTipCard" style="display:none;margin-bottom:14px">
          <div class="card-title">RECORDING: <span id="tipSignName" style="color:var(--accent)"></span></div>
          <p id="tipText" style="font-size:.8rem;color:var(--muted);line-height:1.7"></p>
        </div>

        <div class="btn-row">
          <button class="btn btn-primary" id="recordBtn" onclick="startRecording()" disabled>⏺ Record 80 Samples</button>
          <button class="btn btn-ghost" onclick="stopTrainCam()">⏹ Stop</button>
        </div>
        <p style="font-size:.72rem;color:var(--muted);text-align:center;margin-top:10px">Target: 60+ samples per sign for reliable accuracy</p>
      </div>
    </div>
  </div>

  <!-- ═══════════ TRAIN TAB ═══════════ -->
  <div class="pane panel" id="pane-train">
    <div class="stats-row" id="statsRow"></div>
    <div class="card-title" style="margin-bottom:10px">SAMPLES PER SIGN</div>
    <div class="pgrid" id="pgrid"></div>
    <div class="btn-row" style="margin-top:22px;flex-wrap:wrap;gap:10px">
      <button class="btn btn-green" onclick="doTrain()">🚀 Train Classifier</button>
      <button class="btn btn-ghost" onclick="refreshStats()">🔄 Refresh</button>
      <button class="btn btn-red" onclick="clearData()">🗑 Clear All Data</button>
    </div>
    <div class="log-box" id="logBox">// Training log...\n</div>
  </div>
</div>

<div id="toast"></div>

<script>
// ─── STATE ─────────────────────────────────────────────
let liveStream = null, trainStream = null;
let liveRunning = false, collectRunning = false;
let selectedSign = null, isRecording = false;
let samplesCollected = 0;
const TARGET = 80;

let rawSigns = [];       // raw detected sign words
let nlpSentence = '';    // NLP-corrected sentence
let translatedText = ''; // translated text

let prevSign = null, holdCount = 0;
const HOLD = 20;
let frameCount = 0, lastFpsT = Date.now();

const SIGN_TIPS = {
  "HELLO":"Wave your open hand near your forehead",
  "THANK YOU":"Touch chin with fingertips, then move hand forward",
  "PLEASE":"Rub your open hand on your chest in circles",
  "SORRY":"Rub your closed fist on your chest in circles",
  "YES":"Make a fist and nod it up and down",
  "NO":"Tap index and middle finger to thumb repeatedly",
  "HELP":"Thumbs-up on open palm, raise both hands together",
  "STOP":"Bring your open hand down onto your other palm",
  "WATER":"Make 'W' with fingers, tap it to your chin twice",
  "FOOD":"Bring bunched fingers to mouth repeatedly",
  "HUNGRY":"Move C-shaped hand down your chest",
  "DRINK":"Tilt a 'C' hand to your mouth like drinking",
  "MOTHER":"Tap open hand thumb to chin (spread fingers)",
  "FATHER":"Tap open hand thumb to forehead (spread fingers)",
  "FRIEND":"Hook index fingers together and swap positions",
  "TEACHER":"Flat hands at temples, move forward and then person sign",
  "COME":"Beckon with index finger toward yourself",
  "LEAVE":"Open hands together, move back and close",
  "OPEN":"Two flat hands side by side, open outward",
  "CLOSE":"Two flat hands open, close together",
  "GIVE":"Flat hands forward, palms up",
  "TAKE":"Grab motion pulling back toward yourself",
  "HOME":"Fingertips to mouth, then to cheek",
  "SCHOOL":"Clap hands twice",
  "WORK":"Hit wrist of one fist on the back of other fist",
  "WHAT":"Shrug or wiggle index finger side to side",
  "WHERE":"Shake index finger side to side",
  "WHO":"Circle index finger around mouth",
  "WHY":"Touch forehead with middle finger, bring down to Y shape",
  "HOW":"Knuckles together, rotate outward to flat palms",
  "WAIT":"Open hands, wiggle fingers (like waiting)",
  "GO":"Both index fingers pointing, then flick forward",
};

const CATS = {
  "Greetings & Basics": ["HELLO","THANK YOU","PLEASE","SORRY","YES","NO","HELP","STOP","WAIT","GO"],
  "Daily Needs": ["WATER","FOOD","HUNGRY","DRINK","HOME","SCHOOL","WORK"],
  "Questions": ["WHAT","WHERE","WHO","WHY","HOW"],
  "People": ["MOTHER","FATHER","FRIEND","TEACHER"],
  "Actions": ["COME","LEAVE","OPEN","CLOSE","GIVE","TAKE"]
};

// ─── INIT ──────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  buildSignsList();
  refreshStats();
  checkModel();
  setInterval(checkModel, 12000);
  setInterval(() => {
    if (document.getElementById('pane-train').classList.contains('active')) refreshStats();
  }, 6000);
});

// ─── TABS ───────────────────────────────────────────────
function goTab(name) {
  document.querySelectorAll('.ntab,.pane').forEach(e => e.classList.remove('active'));
  document.querySelector(`[onclick="goTab('${name}')"]`).classList.add('active');
  document.getElementById(`pane-${name}`).classList.add('active');
  if (name === 'train') refreshStats();
}

// ─── LIVE CAMERA ────────────────────────────────────────
async function startLive() {
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({video:{width:1280,height:720}});
    const v = document.getElementById('liveVid');
    v.srcObject = liveStream; await v.play();
    document.getElementById('liveStartBtn').style.display = 'none';
    document.getElementById('liveStopBtn').style.display = 'flex';
    document.getElementById('liveNocam').style.display = 'none';
    document.getElementById('liveRec').classList.add('show');
    document.getElementById('camDot').className = 'dot on';
    document.getElementById('camPillText').textContent = 'Camera on';
    liveRunning = true;
    liveLoop();
    toast('Camera started!', 'inf');
  } catch(e) { toast('Camera error: ' + e.message, 'err'); }
}

function stopLive() {
  if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
  liveRunning = false;
  document.getElementById('liveStartBtn').style.display = 'flex';
  document.getElementById('liveStopBtn').style.display = 'none';
  document.getElementById('liveNocam').style.display = 'flex';
  document.getElementById('liveRec').classList.remove('show');
  document.getElementById('camDot').className = 'dot';
  document.getElementById('camPillText').textContent = 'Camera off';
  document.getElementById('signPop').classList.remove('show');
}

async function liveLoop() {
  const v = document.getElementById('liveVid');
  const pop = document.getElementById('signPop');
  const rawDisp = document.getElementById('rawSignsDisplay');

  async function tick() {
    if (!liveRunning) return;

    // FPS counter
    frameCount++;
    const now = Date.now();
    if (now - lastFpsT > 1000) { frameCount = 0; lastFpsT = now; }

    // Capture frame
    const oc = document.createElement('canvas');
    oc.width = 320; oc.height = 240;
    oc.getContext('2d').drawImage(v, 0, 0, 320, 240);
    const frame = oc.toDataURL('image/jpeg', 0.7);

    try {
      const r = await fetch('/predict', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({frame})
      });
      if (r.ok) {
        const d = await r.json();
        const sign = d.sign, conf = d.confidence || 0;

        if (sign) {
          pop.textContent = sign;
          pop.classList.add('show');

          if (sign === prevSign) holdCount++;
          else { prevSign = sign; holdCount = 1; }

          if (holdCount === HOLD) {
            rawSigns.push(sign);
            if (rawSigns.length > 12) rawSigns.shift();
            rawDisp.textContent = rawSigns.join(' → ');
            document.getElementById('spRaw').textContent = rawSigns.join(' ');
            addChip(sign);
          }
        } else {
          pop.classList.remove('show');
          holdCount = 0;
        }
      }
    } catch(e) {}

    setTimeout(tick, 80); // ~12fps inference
  }
  tick();
}

function addChip(sign) {
  const wrap = document.getElementById('chipWrap');
  const chip = document.createElement('div');
  chip.className = 'chip'; chip.textContent = sign;
  wrap.insertBefore(chip, wrap.firstChild);
  while (wrap.children.length > 10) wrap.removeChild(wrap.lastChild);
}

function clearAll() {
  rawSigns = []; nlpSentence = ''; translatedText = '';
  prevSign = null; holdCount = 0;
  document.getElementById('rawSignsDisplay').textContent = '—';
  document.getElementById('spRaw').textContent = '—';
  document.getElementById('spNlp').textContent = '—';
  document.getElementById('spTranslated').textContent = '—';
  document.getElementById('chipWrap').innerHTML = '';
  // Reset server-side prediction buffer
  fetch('/clear_buffer', {method:'POST'}).catch(()=>{});
}

// ─── NLP ────────────────────────────────────────────────
async function runNLP() {
  if (!rawSigns.length) { toast('No signs detected yet!', 'err'); return; }
  const btn = event.target;
  btn.innerHTML = '<span class="spin"></span> Processing...';
  btn.disabled = true;
  try {
    const r = await fetch('/nlp_correct', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({signs: rawSigns})
    });
    const d = await r.json();
    nlpSentence = d.sentence || rawSigns.join(' ');
    document.getElementById('spNlp').textContent = nlpSentence;
    toast('Sentence corrected!', 'ok');
  } catch(e) {
    toast('NLP error: ' + e.message, 'err');
  } finally {
    btn.innerHTML = 'Correct Sentence'; btn.disabled = false;
  }
}

// ─── TRANSLATION ─────────────────────────────────────────
async function runTranslate() {
  const langCode = document.getElementById('langSelect').value;
  if (!langCode) { toast('Select a language first!', 'err'); return; }
  const textToTranslate = nlpSentence || rawSigns.join(' ');
  if (!textToTranslate || textToTranslate === '—') { toast('No sentence to translate!', 'err'); return; }

  const btn = event.target;
  btn.innerHTML = '<span class="spin"></span>';
  btn.disabled = true;

  try {
    const r = await fetch('/translate', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({text: textToTranslate, lang: langCode})
    });
    const d = await r.json();
    if (d.success) {
      translatedText = d.translated;
      document.getElementById('spTranslated').textContent = translatedText;
      toast('Translated!', 'ok');
    } else {
      toast('Translation error: ' + (d.error||'unknown'), 'err');
    }
  } catch(e) {
    toast('Translation error: ' + e.message, 'err');
  } finally {
    btn.innerHTML = 'Translate →'; btn.disabled = false;
  }
}

// ─── TTS ─────────────────────────────────────────────────
function speakText(which) {
  const text = which === 'translated' ? translatedText : (nlpSentence || rawSigns.join(' '));
  if (!text || text === '—') { toast('Nothing to speak!', 'err'); return; }

  const langCode = which === 'translated' ? document.getElementById('langSelect').value : 'en';
  const langMap = {
    'te':'te-IN','hi':'hi-IN','ta':'ta-IN','kn':'kn-IN',
    'ml':'ml-IN','mr':'mr-IN','bn':'bn-IN','gu':'gu-IN',
    'pa':'pa-IN','ur':'ur-IN',''  :'en-US'
  };

  window.speechSynthesis.cancel();
  const utt = new SpeechSynthesisUtterance(text);
  utt.lang = langMap[langCode] || 'en-US';
  utt.rate = 0.9;
  utt.pitch = 1.0;

  // Try to find a matching voice
  const voices = window.speechSynthesis.getVoices();
  const match = voices.find(v => v.lang.startsWith(utt.lang.split('-')[0]));
  if (match) utt.voice = match;

  window.speechSynthesis.speak(utt);
  toast(`Speaking in ${utt.lang}...`, 'inf');
}

// ─── COLLECT DATA ────────────────────────────────────────
function buildSignsList() {
  const el = document.getElementById('signsList');
  for (const [cat, signs] of Object.entries(CATS)) {
    const h = document.createElement('div'); h.className='cat-head'; h.textContent=cat;
    el.appendChild(h);
    signs.forEach(s => {
      const row = document.createElement('div');
      row.className='srow'; row.id=`srow-${s}`;
      row.innerHTML=`<div class="srow-name">${s}</div><div class="srow-cnt" id="sc-${s}">0</div><div class="srow-tick" id="st-${s}">○</div>`;
      row.onclick=()=>selectSign(s);
      el.appendChild(row);
    });
  }
}

async function selectSign(s) {
  selectedSign = s;
  document.querySelectorAll('.srow').forEach(r=>r.classList.remove('sel'));
  document.getElementById(`srow-${s}`).classList.add('sel');
  document.getElementById('tipSignName').textContent = s;
  document.getElementById('tipText').textContent = SIGN_TIPS[s] || `Perform the ${s} sign clearly.`;
  document.getElementById('signTipCard').style.display='block';
  document.getElementById('recordBtn').disabled = false;
  if (!trainStream) await startTrainCam();
}

async function startTrainCam() {
  try {
    trainStream = await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}});
    const v = document.getElementById('trainVid');
    v.srcObject = trainStream; await v.play();
    document.getElementById('trainNocam').style.display='none';
    collectRunning = true;
  } catch(e) { toast('Camera error: '+e.message,'err'); }
}

function stopTrainCam() {
  if (trainStream) { trainStream.getTracks().forEach(t=>t.stop()); trainStream=null; }
  collectRunning = false;
  document.getElementById('trainNocam').style.display='flex';
  document.getElementById('recordBtn').disabled=true;
}

async function startRecording() {
  if (!selectedSign || isRecording) return;
  isRecording = true; samplesCollected = 0;
  document.getElementById('recordBtn').disabled = true;

  // Countdown
  const cd = document.getElementById('cdNum');
  cd.style.display='block';
  for (let i=3;i>=1;i--) { cd.textContent=i; await sleep(1000); }
  cd.style.display='none';

  document.getElementById('trainRec').textContent = 'RECORDING';
  document.getElementById('trainRec').classList.add('show');
  document.getElementById('ringWrap').style.display='block';
  ringUpdate(0);

  const v = document.getElementById('trainVid');
  while (samplesCollected < TARGET && isRecording) {
    const oc=document.createElement('canvas'); oc.width=320; oc.height=240;
    oc.getContext('2d').drawImage(v,0,0,320,240);
    const frame=oc.toDataURL('image/jpeg',0.7);
    try {
      const r=await fetch('/collect',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({frame,sign:selectedSign})});
      if (r.ok) {
        const d=await r.json();
        if (d.collected) { samplesCollected=d.total_for_sign; ringUpdate(samplesCollected); }
      }
    } catch(e){}
    await sleep(60);
  }

  document.getElementById('trainRec').classList.remove('show');
  document.getElementById('ringWrap').style.display='none';
  isRecording=false;
  document.getElementById('recordBtn').disabled=false;
  toast(`✓ ${samplesCollected} samples saved for ${selectedSign}!`,'ok');
  refreshStats();
}

function ringUpdate(n) {
  const c=188.5, o=c*(1-n/TARGET);
  document.getElementById('ringFill').style.strokeDashoffset=o;
  document.getElementById('ringNum').textContent=n;
}

// ─── TRAIN ───────────────────────────────────────────────
async function doTrain() {
  const log=document.getElementById('logBox');
  log.textContent='// Starting training...\n';
  addLog('Loading dataset from disk...');
  try {
    const r=await fetch('/train',{method:'POST'});
    const d=await r.json();
    if (d.success) {
      addLog(`✓ Done! Accuracy: ${d.accuracy}%`);
      addLog(`✓ Classes trained: ${d.classes}`);
      addLog('✓ Model saved & loaded into memory');
      addLog('→ Go to Live Interpreter and start signing!');
      toast(`Model trained — ${d.accuracy}% accuracy!`,'ok');
      checkModel();
    } else {
      addLog(`✗ Error: ${d.error}`);
      toast('Training failed: '+d.error,'err');
    }
  } catch(e) { addLog('✗ Server error: '+e.message); toast('Error','err'); }
}

function addLog(m) {
  const l=document.getElementById('logBox');
  l.textContent+=m+'\n'; l.scrollTop=l.scrollHeight;
}

async function refreshStats() {
  try {
    const r=await fetch('/stats'); const s=await r.json(); renderStats(s);
  } catch(e){}
}

function renderStats(s) {
  const total=Object.values(s).reduce((a,b)=>a+b,0);
  const ready=Object.values(s).filter(v=>v>=60).length;
  const signs=Object.keys(s).length;
  document.getElementById('statsRow').innerHTML=`
    <div class="stat-box"><div class="stat-n">${total}</div><div class="stat-l">Total Samples</div></div>
    <div class="stat-box"><div class="stat-n">${signs}</div><div class="stat-l">Sign Classes</div></div>
    <div class="stat-box"><div class="stat-n">${ready}</div><div class="stat-l">Ready (60+)</div></div>
    <div class="stat-box"><div class="stat-n">${signs>0?Math.round(total/signs):0}</div><div class="stat-l">Avg Samples</div></div>
  `;
  document.getElementById('pgrid').innerHTML=Object.entries(s).map(([sign,cnt])=>`
    <div class="prow">
      <div class="pname" style="color:${cnt>=60?'var(--accent)':'var(--muted)'}">${sign}</div>
      <div class="pbg"><div class="pfill" style="width:${Math.min(100,(cnt/60)*100)}%;background:${cnt>=60?'var(--accent)':'var(--accent3)'}"></div></div>
      <div class="pcnt">${cnt}</div>
    </div>`).join('');
  // Update collect tab counts
  Object.entries(s).forEach(([sign,cnt])=>{
    const sc=document.getElementById(`sc-${sign}`);
    const st=document.getElementById(`st-${sign}`);
    if(sc) sc.textContent=cnt;
    if(st){ st.textContent=cnt>=60?'✓':cnt>0?'~':'○'; st.style.color=cnt>=60?'var(--accent)':cnt>0?'var(--accent3)':'var(--muted)'; }
  });
}

async function checkModel() {
  try {
    const r=await fetch('/model_status'); const d=await r.json();
    const dot=document.getElementById('modelDot');
    const pill=document.getElementById('modelPillText');
    const card=document.getElementById('modelCard');
    if(d.loaded){
      dot.className='dot on'; pill.textContent=`Model: ${d.accuracy}% acc`;
      card.innerHTML=`<span style="color:var(--accent)">✓ Loaded</span> — ${d.classes} signs · ${d.accuracy}% accuracy`;
    } else {
      dot.className='dot warn'; pill.textContent='No model';
      card.innerHTML=`<span style="color:var(--accent3)">⚠ No model found</span><br><span style="font-size:.78rem">Collect data &amp; train first</span>`;
    }
  } catch(e){}
}

async function clearData() {
  if(!confirm('Delete ALL training data? Cannot be undone.')) return;
  await fetch('/clear_data',{method:'POST'});
  toast('Data cleared','inf'); refreshStats();
}

// ─── UTILS ───────────────────────────────────────────────
function sleep(ms){ return new Promise(r=>setTimeout(r,ms)); }
function toast(msg,type='inf'){
  const el=document.getElementById('toast');
  el.textContent=msg; el.className=`show ${type}`;
  clearTimeout(el._t); el._t=setTimeout(()=>el.className='',3200);
}

// Load voices for TTS early
window.speechSynthesis.getVoices();
window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
</script>
</body>
</html>
"""

# ──────────────────────────────────────────────────────────
# HTTP REQUEST HANDLER
# ──────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass  # silence request logs

    def send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', len(body))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ('/', '/index.html'):
            body = HTML_PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif path == '/stats':
            self.send_json(get_stats())

        elif path == '/model_status':
            global _model, _encoder
            if _model is None:
                _model, _encoder = load_model()
            if _model and _encoder:
                try:
                    with open(MODEL_PATH, 'rb') as f:
                        saved = pickle.load(f)
                    acc = round(saved.get("accuracy", 0) * 100, 1)
                    self.send_json({"loaded": True, "accuracy": acc, "classes": len(_encoder.classes_)})
                except:
                    self.send_json({"loaded": True, "accuracy": 0, "classes": len(_encoder.classes_)})
            else:
                self.send_json({"loaded": False})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        global _pred_buffer, _model, _encoder
        path = urlparse(self.path).path
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length)

        if path == '/predict':
            try:
                data = json.loads(body)
                features, hand_ok = process_frame_b64(data['frame'])
                if hand_ok and features is not None:
                    sign, conf = predict_sign(features)
                    self.send_json({"sign": sign, "confidence": conf, "hand_detected": True})
                else:
                    self.send_json({"sign": None, "confidence": 0, "hand_detected": False})
            except Exception as e:
                self.send_json({"sign": None, "error": str(e)})

        elif path == '/collect':
            try:
                data = json.loads(body)
                sign = data['sign']
                features, hand_ok = process_frame_b64(data['frame'])
                collected = False; total = 0
                if hand_ok and features is not None:
                    with _collect_lock:
                        d = get_collect_data()
                        d["samples"].append(features.tolist())
                        d["labels"].append(sign)
                        save_data(d)
                        collected = True
                        total = sum(1 for l in d["labels"] if l == sign)
                self.send_json({"collected": collected, "total_for_sign": total})
            except Exception as e:
                self.send_json({"collected": False, "error": str(e)})

        elif path == '/train':
            try:
                result = train_model_fn()
                self.send_json(result)
            except Exception as e:
                self.send_json({"success": False, "error": str(e)})

        elif path == '/nlp_correct':
            try:
                data = json.loads(body)
                signs = data.get('signs', [])
                corrected = correct_sentence_with_nlp(signs)
                self.send_json({"sentence": corrected})
            except Exception as e:
                raw = ' '.join(json.loads(body).get('signs', []))
                self.send_json({"sentence": raw, "error": str(e)})

        elif path == '/translate':
            try:
                data = json.loads(body)
                text = data.get('text', '')
                lang = data.get('lang', 'hi')
                result = translate_text(text, lang)
                self.send_json(result)
            except Exception as e:
                self.send_json({"success": False, "error": str(e)})

        elif path == '/clear_buffer':
            with _pred_lock:
                _pred_buffer.clear()
            self.send_json({"cleared": True})

        elif path == '/clear_data':
            try:
                global _collect_data
                _collect_data = {"samples": [], "labels": []}
                save_data(_collect_data)
                self.send_json({"success": True})
            except Exception as e:
                self.send_json({"success": False, "error": str(e)})
        else:
            self.send_response(404); self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()


# ──────────────────────────────────────────────────────────
# STARTUP
# ──────────────────────────────────────────────────────────
def run(port=5000):
    # Pre-warm extractor
    get_extractor()

    print(f"""
╔════════════════════════════════════════════════════════╗
║   🤟  SignSpeak — Enhanced Sign Language Interpreter   ║
╠════════════════════════════════════════════════════════╣
║                                                        ║
║   ➜  http://localhost:{port}                           ║
║                                                        ║
║   NEW FEATURES:                                        ║
║   ✓ Model persists across requests (no more forgetting)║
║   ✓ NLP sentence correction (natural English)          ║
║   ✓ Indian language translation (10 languages)         ║
║   ✓ Text-to-Speech in any translated language          ║
║   ✓ Improved prediction smoothing                      ║
║                                                        ║
║   HOW TO USE:                                          ║
║   1. Collect Data → record 60-80 samples per sign      ║
║   2. Train Model → train the classifier                ║
║   3. Live Interpreter → start signing!                 ║
║   4. Click "Correct Sentence" for proper English       ║
║   5. Select language → Translate                       ║
║   6. Press 🔊 to hear it spoken aloud                  ║
║                                                        ║
║   Press Ctrl+C to stop                                 ║
╚════════════════════════════════════════════════════════╝
""")
    server = HTTPServer(('0.0.0.0', port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STOPPED]")


if __name__ == '__main__':
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    run(port)
