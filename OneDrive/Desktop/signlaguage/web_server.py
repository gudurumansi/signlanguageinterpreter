#!/usr/bin/env python3
"""
Sign Language Web Server
Serves the browser-based training & inference UI
Run: python web_server.py
Then open: http://localhost:5000
"""

import os, json, time, pickle, threading, base64
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np

# Attempt imports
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

SIGN_CATEGORIES = {
    "Greetings & Basics": ["HELLO","THANK YOU","PLEASE","SORRY","YES","NO","HELP","STOP","WAIT","GO"],
    "Daily Needs":        ["WATER","FOOD","HUNGRY","DRINK","HOME","SCHOOL","WORK"],
    "Questions":          ["WHAT","WHERE","WHO","WHY","HOW"],
    "People":             ["MOTHER","FATHER","FRIEND","TEACHER"],
    "Actions":            ["COME","LEAVE","OPEN","CLOSE","GIVE","TAKE"]
}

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

def train_model():
    data = load_data()
    if len(data["labels"]) < 20:
        return {"success": False, "error": "Not enough training data"}
    X = np.array(data["samples"])
    y = np.array(data["labels"])
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_enc, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({"model": clf, "encoder": le, "accuracy": float(acc)}, f)
    return {"success": True, "accuracy": round(acc * 100, 1), "classes": len(le.classes_)}

def load_model():
    if not os.path.exists(MODEL_PATH): return None, None
    with open(MODEL_PATH, 'rb') as f: saved = pickle.load(f)
    return saved["model"], saved["encoder"]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SignSpeak — Sign Language Interpreter</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;800&display=swap');

  :root {
    --bg: #050810;
    --surface: #0d1220;
    --surface2: #141928;
    --accent: #00e5ff;
    --accent2: #7c3aed;
    --accent3: #10b981;
    --danger: #ef4444;
    --warn: #f59e0b;
    --text: #e2e8f0;
    --muted: #4a5568;
    --border: rgba(0,229,255,0.12);
    --glow: 0 0 20px rgba(0,229,255,0.25);
  }

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'Sora', sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* ANIMATED BACKGROUND */
  body::before {
    content: '';
    position: fixed; inset: 0;
    background:
      radial-gradient(ellipse 60% 50% at 20% 20%, rgba(124,58,237,0.08) 0%, transparent 60%),
      radial-gradient(ellipse 50% 60% at 80% 80%, rgba(0,229,255,0.06) 0%, transparent 60%);
    pointer-events: none; z-index: 0;
  }

  .container { max-width: 1400px; margin: 0 auto; padding: 0 24px; position: relative; z-index: 1; }

  /* HEADER */
  header {
    padding: 24px 0 20px;
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }
  .logo { display: flex; align-items: center; gap: 12px; }
  .logo-icon {
    width: 44px; height: 44px;
    background: linear-gradient(135deg, var(--accent2), var(--accent));
    border-radius: 12px;
    display: grid; place-items: center;
    font-size: 22px;
  }
  .logo-text { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.5px; }
  .logo-text span { color: var(--accent); }
  .logo-sub { font-size: 0.7rem; color: var(--muted); font-family: 'Space Mono', monospace; letter-spacing: 2px; text-transform: uppercase; }

  .status-pill {
    display: flex; align-items: center; gap: 8px;
    padding: 8px 16px; border-radius: 100px;
    background: var(--surface); border: 1px solid var(--border);
    font-size: 0.8rem; color: var(--muted); font-family: 'Space Mono', monospace;
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .status-dot.active { background: var(--accent3); box-shadow: 0 0 8px var(--accent3); animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

  /* TABS */
  .tabs { display: flex; gap: 4px; padding: 20px 0 0; }
  .tab {
    padding: 10px 24px; border-radius: 8px 8px 0 0;
    font-size: 0.85rem; font-weight: 600; cursor: pointer;
    border: 1px solid transparent; border-bottom: none;
    color: var(--muted); transition: all 0.2s; letter-spacing: 0.5px;
  }
  .tab:hover { color: var(--text); background: var(--surface); }
  .tab.active { color: var(--accent); background: var(--surface); border-color: var(--border); }

  .tab-content { display: none; }
  .tab-content.active { display: block; }

  /* PANEL */
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 0 16px 16px 16px;
    padding: 32px;
  }

  /* LIVE VIEW */
  .live-grid { display: grid; grid-template-columns: 1fr 380px; gap: 24px; }

  .video-wrap {
    position: relative; border-radius: 16px; overflow: hidden;
    background: #000; aspect-ratio: 16/9;
    border: 1px solid var(--border);
    box-shadow: var(--glow);
  }
  #videoEl { width: 100%; height: 100%; object-fit: cover; display: block; transform: scaleX(-1); }
  #canvasEl { position: absolute; inset: 0; width: 100%; height: 100%; transform: scaleX(-1); }

  .cam-overlay {
    position: absolute; inset: 0; pointer-events: none;
    background: linear-gradient(to top, rgba(5,8,16,0.8) 0%, transparent 40%);
  }
  .cam-overlay-top {
    position: absolute; top: 0; left: 0; right: 0; height: 60px;
    background: linear-gradient(to bottom, rgba(5,8,16,0.7) 0%, transparent 100%);
    display: flex; align-items: center; padding: 0 16px;
  }
  .rec-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--danger); animation: pulse 1s infinite; margin-right: 8px; }

  .sign-display {
    position: absolute; bottom: 60px; left: 0; right: 0; text-align: center;
  }
  .sign-word {
    font-size: 3rem; font-weight: 800; color: #fff;
    text-shadow: 0 0 30px var(--accent), 0 2px 8px rgba(0,0,0,0.8);
    letter-spacing: 2px; transition: all 0.2s;
  }
  .conf-bar-wrap {
    width: 200px; height: 6px; background: rgba(255,255,255,0.1);
    border-radius: 3px; margin: 8px auto 0;
  }
  .conf-bar { height: 100%; border-radius: 3px; background: var(--accent3); transition: width 0.2s; }

  .sentence-bar {
    position: absolute; bottom: 0; left: 0; right: 0;
    padding: 12px 20px; background: rgba(5,8,16,0.9);
    display: flex; align-items: center; gap: 10px;
    border-top: 1px solid var(--border);
  }
  .sentence-label { font-size: 0.65rem; color: var(--accent2); letter-spacing: 2px; font-family: 'Space Mono'; text-transform: uppercase; white-space: nowrap; }
  .sentence-text { font-size: 1rem; font-weight: 600; color: var(--text); flex: 1; }

  /* RIGHT PANEL */
  .right-panel { display: flex; flex-direction: column; gap: 16px; }

  .card {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px;
  }
  .card-title {
    font-size: 0.7rem; letter-spacing: 2px; text-transform: uppercase;
    color: var(--muted); font-family: 'Space Mono'; margin-bottom: 14px;
  }

  .cam-btn {
    width: 100%; padding: 14px; border-radius: 10px; cursor: pointer;
    font-size: 1rem; font-weight: 700; font-family: 'Sora'; letter-spacing: 0.5px;
    border: none; transition: all 0.2s; display: flex; align-items: center; justify-content: center; gap: 8px;
  }
  .cam-btn.start { background: linear-gradient(135deg, var(--accent2), var(--accent)); color: #fff; }
  .cam-btn.stop  { background: linear-gradient(135deg, var(--danger), #b91c1c); color: #fff; }
  .cam-btn:hover { transform: translateY(-1px); filter: brightness(1.1); }

  .clear-btn {
    width: 100%; margin-top: 10px; padding: 10px; border-radius: 8px;
    background: transparent; border: 1px solid var(--border); color: var(--muted);
    cursor: pointer; font-family: 'Sora'; font-size: 0.85rem; transition: all 0.2s;
  }
  .clear-btn:hover { border-color: var(--accent); color: var(--accent); }

  /* Recent signs list */
  .sign-history { display: flex; flex-wrap: wrap; gap: 6px; min-height: 48px; }
  .sign-chip {
    padding: 4px 12px; border-radius: 100px; font-size: 0.75rem; font-weight: 600;
    background: linear-gradient(135deg, rgba(124,58,237,0.3), rgba(0,229,255,0.2));
    border: 1px solid var(--border); color: var(--text);
    animation: popIn 0.2s ease-out;
  }
  @keyframes popIn { from{transform:scale(0.7);opacity:0} to{transform:scale(1);opacity:1} }

  /* MODEL STATUS */
  .model-status { display: flex; align-items: center; gap: 10px; }
  .model-status-icon { font-size: 1.5rem; }
  .model-status-text .title { font-weight: 700; font-size: 0.95rem; }
  .model-status-text .sub { font-size: 0.75rem; color: var(--muted); }

  /* TRAINING TAB */
  .train-grid { display: grid; grid-template-columns: 320px 1fr; gap: 24px; }

  .signs-list { display: flex; flex-direction: column; gap: 4px; max-height: 680px; overflow-y: auto; }
  .signs-list::-webkit-scrollbar { width: 4px; }
  .signs-list::-webkit-scrollbar-track { background: transparent; }
  .signs-list::-webkit-scrollbar-thumb { background: var(--muted); border-radius: 2px; }

  .cat-label {
    font-size: 0.62rem; letter-spacing: 2px; text-transform: uppercase;
    color: var(--accent2); font-family: 'Space Mono'; padding: 10px 8px 4px;
  }
  .sign-row {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 12px; border-radius: 8px; cursor: pointer;
    border: 1px solid transparent; transition: all 0.15s;
  }
  .sign-row:hover { background: var(--surface2); border-color: var(--border); }
  .sign-row.selected { background: rgba(0,229,255,0.08); border-color: var(--accent); }
  .sign-name { font-size: 0.9rem; font-weight: 600; flex: 1; }
  .sign-count { font-size: 0.7rem; font-family: 'Space Mono'; color: var(--muted); }
  .sign-tick { font-size: 0.85rem; }

  /* Recording area */
  .record-area { display: flex; flex-direction: column; gap: 20px; }
  .record-video-wrap {
    border-radius: 16px; overflow: hidden; position: relative;
    background: #000; aspect-ratio: 16/9; border: 1px solid var(--border);
  }
  #trainVideo { width: 100%; height: 100%; object-fit: cover; transform: scaleX(-1); }
  #trainCanvas { position: absolute; inset: 0; width: 100%; height: 100%; transform: scaleX(-1); }

  .record-overlay {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; pointer-events: none;
  }
  .countdown-num {
    font-size: 8rem; font-weight: 800; color: var(--accent);
    text-shadow: 0 0 60px var(--accent); display: none;
    font-family: 'Space Mono';
  }
  .recording-badge {
    padding: 8px 20px; border-radius: 100px;
    background: rgba(239,68,68,0.9); color: #fff;
    font-size: 0.9rem; font-weight: 700; letter-spacing: 1px; display: none;
    align-items: center; gap: 8px;
  }

  .progress-ring-wrap { position: relative; width: 80px; height: 80px; display: none; }
  .progress-ring-wrap svg { transform: rotate(-90deg); }
  circle.track { fill: none; stroke: rgba(255,255,255,0.1); stroke-width: 6; }
  circle.fill  { fill: none; stroke: var(--accent3); stroke-width: 6; stroke-linecap: round; transition: stroke-dashoffset 0.1s; }
  .progress-count {
    position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
    font-size: 1rem; font-weight: 700; font-family: 'Space Mono';
  }

  .btn-row { display: flex; gap: 12px; }
  .btn {
    flex: 1; padding: 14px; border-radius: 10px; cursor: pointer;
    font-size: 0.95rem; font-weight: 700; font-family: 'Sora';
    border: none; transition: all 0.2s; letter-spacing: 0.3px;
  }
  .btn-primary { background: linear-gradient(135deg, var(--accent2), var(--accent)); color: #fff; }
  .btn-secondary { background: var(--surface2); border: 1px solid var(--border); color: var(--text); }
  .btn-success { background: linear-gradient(135deg, #059669, var(--accent3)); color: #fff; }
  .btn-danger { background: linear-gradient(135deg, #b91c1c, var(--danger)); color: #fff; }
  .btn:hover:not(:disabled) { transform: translateY(-1px); filter: brightness(1.1); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }

  /* TRAIN MODEL TAB */
  .overview-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-bottom: 24px; }
  .stat-card {
    background: var(--surface2); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px; text-align: center;
  }
  .stat-num { font-size: 2.2rem; font-weight: 800; color: var(--accent); font-family: 'Space Mono'; }
  .stat-label { font-size: 0.7rem; color: var(--muted); letter-spacing: 1px; margin-top: 4px; }

  .progress-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .sign-progress-item { display: flex; align-items: center; gap: 8px; }
  .sign-progress-bar-bg { flex: 1; height: 4px; background: rgba(255,255,255,0.06); border-radius: 2px; }
  .sign-progress-bar { height: 4px; border-radius: 2px; background: var(--accent3); transition: width 0.5s; }
  .sign-progress-name { font-size: 0.7rem; width: 80px; }
  .sign-progress-count { font-size: 0.65rem; color: var(--muted); font-family: 'Space Mono'; width: 30px; text-align: right; }

  .train-log {
    background: #000; border: 1px solid var(--border); border-radius: 10px;
    padding: 16px; font-family: 'Space Mono'; font-size: 0.75rem; color: var(--accent3);
    min-height: 120px; max-height: 200px; overflow-y: auto; white-space: pre-wrap;
    margin-top: 16px;
  }

  /* Toast */
  #toast {
    position: fixed; bottom: 30px; right: 30px; z-index: 1000;
    padding: 14px 24px; border-radius: 12px; font-weight: 600;
    background: var(--surface2); border: 1px solid var(--border);
    transform: translateY(80px); opacity: 0; transition: all 0.3s;
    max-width: 320px;
  }
  #toast.show { transform: translateY(0); opacity: 1; }
  #toast.success { border-color: var(--accent3); color: var(--accent3); }
  #toast.error   { border-color: var(--danger); color: var(--danger); }
  #toast.info    { border-color: var(--accent); color: var(--accent); }

  .no-cam {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 12px; color: var(--muted);
  }
  .no-cam-icon { font-size: 3rem; opacity: 0.4; }

  @media (max-width: 900px) {
    .live-grid, .train-grid { grid-template-columns: 1fr; }
    .progress-grid { grid-template-columns: repeat(2,1fr); }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="logo">
      <div class="logo-icon">🤟</div>
      <div>
        <div class="logo-text">Sign<span>Speak</span></div>
        <div class="logo-sub">Real-Time Sign Language Interpreter</div>
      </div>
    </div>
    <div class="status-pill">
      <div class="status-dot" id="modelDot"></div>
      <span id="modelStatusText">Checking model...</span>
    </div>
  </header>

  <div class="tabs">
    <div class="tab active" onclick="switchTab('live')">🔴 Live Interpreter</div>
    <div class="tab" onclick="switchTab('collect')">📹 Collect Data</div>
    <div class="tab" onclick="switchTab('train')">🧠 Train Model</div>
  </div>

  <!-- ══════════════ LIVE TAB ══════════════ -->
  <div class="tab-content active panel" id="tab-live">
    <div class="live-grid">
      <div>
        <div class="video-wrap">
          <video id="videoEl" autoplay playsinline muted></video>
          <canvas id="canvasEl"></canvas>
          <div class="cam-overlay"></div>
          <div class="cam-overlay-top">
            <div class="rec-dot" id="liveRecDot" style="display:none"></div>
            <span id="liveFps" style="font-size:0.7rem;color:rgba(255,255,255,0.5);font-family:'Space Mono'"></span>
          </div>
          <div class="sign-display" id="signDisplay" style="display:none">
            <div class="sign-word" id="signWord"></div>
            <div class="conf-bar-wrap"><div class="conf-bar" id="confBar" style="width:0%"></div></div>
          </div>
          <div class="sentence-bar">
            <div class="sentence-label">Sentence</div>
            <div class="sentence-text" id="sentenceText">—</div>
          </div>
          <div class="no-cam" id="noCam">
            <div class="no-cam-icon">📷</div>
            <div>Start camera to begin</div>
          </div>
        </div>
      </div>

      <div class="right-panel">
        <div class="card">
          <div class="card-title">Camera Control</div>
          <button class="cam-btn start" id="liveStartBtn" onclick="startLive()">▶ Start Camera</button>
          <button class="cam-btn stop" id="liveStopBtn" onclick="stopLive()" style="display:none">⏹ Stop Camera</button>
          <button class="clear-btn" onclick="clearSentence()">🗑 Clear Sentence</button>
        </div>

        <div class="card">
          <div class="card-title">Model Status</div>
          <div class="model-status" id="modelStatusCard">
            <div class="model-status-icon">⏳</div>
            <div class="model-status-text">
              <div class="title">Checking...</div>
              <div class="sub">Loading model info</div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-title">Recent Signs</div>
          <div class="sign-history" id="signHistory"></div>
        </div>

        <div class="card">
          <div class="card-title">How It Works</div>
          <p style="font-size:0.8rem;color:var(--muted);line-height:1.7">
            1. Train the model with your signs in the <b style="color:var(--text)">Collect Data</b> tab<br>
            2. Train the classifier in the <b style="color:var(--text)">Train Model</b> tab<br>
            3. Come back here and start signing!<br><br>
            Signs held for ~0.7s are added to the sentence automatically.
          </p>
        </div>
      </div>
    </div>
  </div>

  <!-- ══════════════ COLLECT TAB ══════════════ -->
  <div class="tab-content panel" id="tab-collect">
    <div class="train-grid">
      <div>
        <div class="card-title" style="margin-bottom:12px">SELECT SIGN TO RECORD</div>
        <div class="signs-list" id="signsList"></div>
      </div>

      <div class="record-area">
        <div class="record-video-wrap">
          <video id="trainVideo" autoplay playsinline muted></video>
          <canvas id="trainCanvas"></canvas>
          <div class="record-overlay" id="recordOverlay">
            <div class="countdown-num" id="countdownNum"></div>
            <div class="recording-badge" id="recordingBadge">
              <div style="width:8px;height:8px;border-radius:50%;background:#fff;animation:pulse 0.5s infinite"></div>
              RECORDING
            </div>
            <div class="progress-ring-wrap" id="progressRingWrap">
              <svg width="80" height="80" viewBox="0 0 80 80">
                <circle class="track" cx="40" cy="40" r="34"/>
                <circle class="fill" id="progressCircle" cx="40" cy="40" r="34"
                  stroke-dasharray="213.6" stroke-dashoffset="213.6"/>
              </svg>
              <div class="progress-count" id="progressCount">0</div>
            </div>
          </div>
          <div class="no-cam" id="trainNoCam"><div class="no-cam-icon">📷</div><div>Select a sign and start recording</div></div>
        </div>

        <div class="card" id="selectedSignInfo" style="display:none">
          <div class="card-title">RECORDING: <span id="selectedSignName" style="color:var(--accent)"></span></div>
          <p id="selectedSignTip" style="font-size:0.8rem;color:var(--muted);line-height:1.7"></p>
        </div>

        <div class="btn-row">
          <button class="btn btn-primary" id="recordBtn" onclick="startRecording()" disabled>⏺ Record 80 Samples</button>
          <button class="btn btn-secondary" onclick="stopTrainCam()">⏹ Stop Camera</button>
        </div>
        <div style="font-size:0.75rem;color:var(--muted);text-align:center">
          Target: 60+ samples per sign for good accuracy
        </div>
      </div>
    </div>
  </div>

  <!-- ══════════════ TRAIN TAB ══════════════ -->
  <div class="tab-content panel" id="tab-train">
    <div class="overview-grid" id="statsGrid"></div>

    <div class="card-title" style="margin-bottom:12px">SAMPLES PER SIGN</div>
    <div class="progress-grid" id="progressGrid"></div>

    <div style="margin-top:24px;display:flex;gap:12px;flex-wrap:wrap">
      <button class="btn btn-success" onclick="trainModel()" style="max-width:240px">🚀 Train Model</button>
      <button class="btn btn-secondary" onclick="refreshStats()" style="max-width:180px">🔄 Refresh Stats</button>
      <button class="btn btn-danger" onclick="clearData()" style="max-width:180px">🗑 Clear All Data</button>
    </div>

    <div class="train-log" id="trainLog">// Training log will appear here...\n</div>
  </div>
</div>

<div id="toast"></div>

<script>
// ─── STATE ───────────────────────────────────
let liveStream = null, trainStream = null;
let liveRunning = false, collectRunning = false;
let selectedSign = null, isRecording = false;
let samplesCollected = 0, targetSamples = 80;
let sentence = [], recentSigns = [];
let liveInterval = null, collectInterval = null;
let prevSign = null, signHoldCount = 0;
const HOLD_THRESHOLD = 20;
let lastFpsTime = Date.now(), frameCount = 0;
let modelLoaded = false;

// MediaPipe Hands (loaded via CDN)
let mpHands = null, hands = null, camera = null;

// ─── INIT ───────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  buildSignsList();
  refreshStats();
  checkModel();
  loadMediaPipe();
});

async function loadMediaPipe() {
  // Load MediaPipe from CDN
  if (window.Hands) return;
  const script = document.createElement('script');
  script.src = 'https://cdn.jsdelivr.net/npm/@mediapipe/hands/hands.js';
  document.head.appendChild(script);
  await new Promise(r => script.onload = r);
}

// ─── TABS ────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab, .tab-content').forEach(el => el.classList.remove('active'));
  document.querySelector(`[onclick="switchTab('${name}')"]`).classList.add('active');
  document.getElementById(`tab-${name}`).classList.add('active');
  if (name === 'train') refreshStats();
}

// ─── LIVE CAMERA ─────────────────────────────
async function startLive() {
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
    const vid = document.getElementById('videoEl');
    vid.srcObject = liveStream;
    await vid.play();
    document.getElementById('liveStartBtn').style.display = 'none';
    document.getElementById('liveStopBtn').style.display = 'flex';
    document.getElementById('noCam').style.display = 'none';
    document.getElementById('liveRecDot').style.display = 'block';
    liveRunning = true;
    runLiveInference();
    toast('Camera started!', 'info');
  } catch(e) {
    toast('Camera access denied: ' + e.message, 'error');
  }
}

function stopLive() {
  if (liveStream) { liveStream.getTracks().forEach(t => t.stop()); liveStream = null; }
  liveRunning = false;
  clearInterval(liveInterval);
  document.getElementById('liveStartBtn').style.display = 'flex';
  document.getElementById('liveStopBtn').style.display = 'none';
  document.getElementById('noCam').style.display = 'flex';
  document.getElementById('liveRecDot').style.display = 'none';
  document.getElementById('signDisplay').style.display = 'none';
}

function clearSentence() {
  sentence = [];
  recentSigns = [];
  document.getElementById('sentenceText').textContent = '—';
  document.getElementById('signHistory').innerHTML = '';
  prevSign = null; signHoldCount = 0;
}

// Live inference loop — sends frames to Python backend
async function runLiveInference() {
  const vid = document.getElementById('videoEl');
  const canvas = document.getElementById('canvasEl');
  const ctx = canvas.getContext('2d');

  async function frame() {
    if (!liveRunning) return;

    canvas.width = vid.videoWidth || 640;
    canvas.height = vid.videoHeight || 360;

    // FPS
    frameCount++;
    const now = Date.now();
    if (now - lastFpsTime > 1000) {
      document.getElementById('liveFps').textContent = `${frameCount} FPS`;
      frameCount = 0; lastFpsTime = now;
    }

    // Send frame to backend for inference
    const offscreen = document.createElement('canvas');
    offscreen.width = 320; offscreen.height = 240;
    const oc = offscreen.getContext('2d');
    oc.drawImage(vid, 0, 0, 320, 240);
    const dataURL = offscreen.toDataURL('image/jpeg', 0.7);

    try {
      const resp = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ frame: dataURL })
      });
      if (resp.ok) {
        const result = await resp.json();
        handlePrediction(result.sign, result.confidence || 0);
      }
    } catch(e) {}

    requestAnimationFrame(frame);
  }
  frame();
}

function handlePrediction(sign, conf) {
  const display = document.getElementById('signDisplay');
  const word = document.getElementById('signWord');
  const confBar = document.getElementById('confBar');

  if (sign) {
    display.style.display = 'block';
    word.textContent = sign;
    confBar.style.width = (conf * 100) + '%';

    // Sentence building with hold threshold
    if (sign === prevSign) {
      signHoldCount++;
    } else {
      prevSign = sign; signHoldCount = 1;
    }
    if (signHoldCount === HOLD_THRESHOLD) {
      sentence.push(sign);
      if (sentence.length > 10) sentence.shift();
      document.getElementById('sentenceText').textContent = sentence.join(' → ');
      addToHistory(sign);
    }
  } else {
    display.style.display = 'none';
    signHoldCount = 0;
  }
}

function addToHistory(sign) {
  recentSigns.unshift(sign);
  if (recentSigns.length > 8) recentSigns.pop();
  const hist = document.getElementById('signHistory');
  hist.innerHTML = recentSigns.map(s =>
    `<div class="sign-chip">${s}</div>`
  ).join('');
}

// ─── COLLECT DATA ────────────────────────────
const SIGN_TIPS = {
  "HELLO": "Wave your hand near your forehead",
  "THANK YOU": "Touch your chin and move hand forward",
  "PLEASE": "Rub your chest in a circular motion",
  "SORRY": "Rub your fist on your chest in circles",
  "YES": "Make a fist and nod it up and down",
  "NO": "Extend index and middle finger, tap them to thumb",
  "HELP": "Thumbs up placed on open palm, raise both hands",
  "STOP": "Strike your open palm with your other hand",
  "WATER": "Make 'W' shape, tap to chin twice",
  "FOOD": "Bring fingers to mouth",
  "HUNGRY": "C-shaped hand moves down chest",
  "MOTHER": "Open hand, thumb touches chin",
  "FATHER": "Open hand, thumb touches forehead",
};

function buildSignsList() {
  const container = document.getElementById('signsList');
  const CATEGORIES = {
    "Greetings & Basics": ["HELLO","THANK YOU","PLEASE","SORRY","YES","NO","HELP","STOP","WAIT","GO"],
    "Daily Needs": ["WATER","FOOD","HUNGRY","DRINK","HOME","SCHOOL","WORK"],
    "Questions": ["WHAT","WHERE","WHO","WHY","HOW"],
    "People": ["MOTHER","FATHER","FRIEND","TEACHER"],
    "Actions": ["COME","LEAVE","OPEN","CLOSE","GIVE","TAKE"]
  };
  for (const [cat, signs] of Object.entries(CATEGORIES)) {
    const catLabel = document.createElement('div');
    catLabel.className = 'cat-label'; catLabel.textContent = cat;
    container.appendChild(catLabel);
    signs.forEach(sign => {
      const row = document.createElement('div');
      row.className = 'sign-row'; row.id = `signrow-${sign}`;
      row.innerHTML = `<div class="sign-name">${sign}</div><div class="sign-count" id="cnt-${sign}">0</div><div class="sign-tick" id="tick-${sign}">○</div>`;
      row.onclick = () => selectSign(sign);
      container.appendChild(row);
    });
  }
}

async function selectSign(sign) {
  selectedSign = sign;
  document.querySelectorAll('.sign-row').forEach(r => r.classList.remove('selected'));
  document.getElementById(`signrow-${sign}`).classList.add('selected');
  document.getElementById('selectedSignName').textContent = sign;
  document.getElementById('selectedSignTip').textContent = SIGN_TIPS[sign] || `Perform the ${sign} sign clearly for the camera.`;
  document.getElementById('selectedSignInfo').style.display = 'block';
  document.getElementById('recordBtn').disabled = false;
  // Start train camera if not running
  if (!trainStream) await startTrainCam();
}

async function startTrainCam() {
  try {
    trainStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    const vid = document.getElementById('trainVideo');
    vid.srcObject = trainStream; await vid.play();
    document.getElementById('trainNoCam').style.display = 'none';
    collectRunning = true;
    runLandmarkOverlay();
  } catch(e) {
    toast('Camera error: ' + e.message, 'error');
  }
}

function stopTrainCam() {
  if (trainStream) { trainStream.getTracks().forEach(t => t.stop()); trainStream = null; }
  collectRunning = false;
  document.getElementById('trainNoCam').style.display = 'flex';
  document.getElementById('recordBtn').disabled = true;
}

function runLandmarkOverlay() {
  const vid = document.getElementById('trainVideo');
  const canvas = document.getElementById('trainCanvas');
  const ctx = canvas.getContext('2d');
  function frame() {
    if (!collectRunning) return;
    canvas.width = vid.videoWidth || 640;
    canvas.height = vid.videoHeight || 480;
    requestAnimationFrame(frame);
  }
  frame();
}

async function startRecording() {
  if (!selectedSign || isRecording) return;
  isRecording = true;
  samplesCollected = 0;
  document.getElementById('recordBtn').disabled = true;

  // Countdown
  const countEl = document.getElementById('countdownNum');
  countEl.style.display = 'block';
  for (let i = 3; i >= 1; i--) {
    countEl.textContent = i;
    await sleep(1000);
  }
  countEl.style.display = 'none';

  // Show recording badge & progress
  document.getElementById('recordingBadge').style.display = 'flex';
  document.getElementById('progressRingWrap').style.display = 'block';
  updateProgressRing(0);

  // Stream frames to backend for recording
  const vid = document.getElementById('trainVideo');
  while (samplesCollected < targetSamples && isRecording) {
    const offscreen = document.createElement('canvas');
    offscreen.width = 320; offscreen.height = 240;
    const oc = offscreen.getContext('2d');
    oc.drawImage(vid, 0, 0, 320, 240);
    const dataURL = offscreen.toDataURL('image/jpeg', 0.7);

    try {
      const resp = await fetch('/collect', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ frame: dataURL, sign: selectedSign })
      });
      if (resp.ok) {
        const r = await resp.json();
        if (r.collected) {
          samplesCollected = r.total_for_sign;
          updateProgressRing(samplesCollected);
        }
      }
    } catch(e) {}
    await sleep(50);
  }

  // Done
  document.getElementById('recordingBadge').style.display = 'none';
  document.getElementById('progressRingWrap').style.display = 'none';
  isRecording = false;
  document.getElementById('recordBtn').disabled = false;
  toast(`✓ Recorded ${samplesCollected} samples for ${selectedSign}!`, 'success');
  refreshStats();
}

function updateProgressRing(count) {
  const circumference = 213.6;
  const pct = count / targetSamples;
  const offset = circumference * (1 - pct);
  document.getElementById('progressCircle').style.strokeDashoffset = offset;
  document.getElementById('progressCount').textContent = count;
}

// ─── TRAIN MODEL ─────────────────────────────
async function trainModel() {
  const log = document.getElementById('trainLog');
  log.textContent = '// Starting training...\n';
  appendLog('Loading dataset...');
  try {
    const resp = await fetch('/train', { method: 'POST' });
    const r = await resp.json();
    if (r.success) {
      appendLog(`✓ Training complete!`);
      appendLog(`  Accuracy: ${r.accuracy}%`);
      appendLog(`  Classes: ${r.classes}`);
      appendLog(`  Model saved to disk.`);
      toast(`Model trained! Accuracy: ${r.accuracy}%`, 'success');
      checkModel();
    } else {
      appendLog(`✗ Error: ${r.error}`);
      toast('Training failed: ' + r.error, 'error');
    }
  } catch(e) {
    appendLog('✗ Server error: ' + e.message);
    toast('Server error', 'error');
  }
}

function appendLog(msg) {
  const log = document.getElementById('trainLog');
  log.textContent += msg + '\n';
  log.scrollTop = log.scrollHeight;
}

async function refreshStats() {
  try {
    const resp = await fetch('/stats');
    const stats = await resp.json();
    updateStatsUI(stats);
  } catch(e) {}
}

function updateStatsUI(stats) {
  const total = Object.values(stats).reduce((a,b) => a+b, 0);
  const ready = Object.values(stats).filter(v => v >= 60).length;
  const signs = Object.keys(stats).length;

  document.getElementById('statsGrid').innerHTML = `
    <div class="stat-card"><div class="stat-num">${total}</div><div class="stat-label">Total Samples</div></div>
    <div class="stat-card"><div class="stat-num">${signs}</div><div class="stat-label">Sign Classes</div></div>
    <div class="stat-card"><div class="stat-num">${ready}</div><div class="stat-label">Ready (60+)</div></div>
    <div class="stat-card"><div class="stat-num">${signs > 0 ? Math.round(total/signs) : 0}</div><div class="stat-label">Avg Samples</div></div>
  `;

  // Progress bars
  const maxCount = Math.max(...Object.values(stats), 60);
  document.getElementById('progressGrid').innerHTML = Object.entries(stats).map(([sign, count]) => `
    <div class="sign-progress-item">
      <div class="sign-progress-name" style="font-size:0.7rem;color:${count>=60?'var(--accent3)':'var(--muted)'}">${sign}</div>
      <div class="sign-progress-bar-bg">
        <div class="sign-progress-bar" style="width:${Math.min(100,(count/60)*100)}%;background:${count>=60?'var(--accent3)':'var(--warn)'}"></div>
      </div>
      <div class="sign-progress-count">${count}</div>
    </div>
  `).join('');

  // Update signs list counts
  Object.entries(stats).forEach(([sign, count]) => {
    const el = document.getElementById(`cnt-${sign}`);
    const tick = document.getElementById(`tick-${sign}`);
    if (el) el.textContent = count;
    if (tick) { tick.textContent = count >= 60 ? '✓' : count > 0 ? '~' : '○'; tick.style.color = count>=60?'var(--accent3)':count>0?'var(--warn)':'var(--muted)'; }
  });
}

async function checkModel() {
  try {
    const resp = await fetch('/model_status');
    const r = await resp.json();
    modelLoaded = r.loaded;
    document.getElementById('modelDot').className = 'status-dot' + (r.loaded ? ' active' : '');
    document.getElementById('modelStatusText').textContent = r.loaded ? `Model ready (${r.accuracy}% acc)` : 'No model trained';
    document.getElementById('modelStatusCard').innerHTML = r.loaded ? `
      <div class="model-status-icon">✅</div>
      <div class="model-status-text">
        <div class="title">Model Loaded</div>
        <div class="sub">${r.classes} signs · ${r.accuracy}% accuracy</div>
      </div>` : `
      <div class="model-status-icon">⚠️</div>
      <div class="model-status-text">
        <div class="title">No Model Found</div>
        <div class="sub">Collect data & train first</div>
      </div>`;
  } catch(e) {}
}

async function clearData() {
  if (!confirm('Clear ALL training data? This cannot be undone.')) return;
  try {
    await fetch('/clear_data', { method: 'POST' });
    toast('Training data cleared', 'info');
    refreshStats();
  } catch(e) {}
}

// ─── HELPERS ─────────────────────────────────
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function toast(msg, type='info') {
  const el = document.getElementById('toast');
  el.textContent = msg; el.className = `show ${type}`;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.className = '', 3000);
}

// Auto-refresh stats when on train tab
setInterval(() => {
  if (document.getElementById('tab-train').classList.contains('active')) refreshStats();
}, 5000);

setInterval(checkModel, 10000);
</script>
</body>
</html>
"""

# ─────────────────────────────────────────────
# MEDIAPIPE SERVER-SIDE PROCESSING
# ─────────────────────────────────────────────
_mp_initialized = False
_extractor = None

def get_extractor():
    global _extractor
    if _extractor is None and MEDIAPIPE_OK:
        try:
            import sys
            sys.path.insert(0, BASE_DIR)
            from sign_recognizer import LandmarkExtractor
            _extractor = LandmarkExtractor()
        except: pass
    return _extractor

def process_frame_b64(data_url):
    """Decode base64 image, run MediaPipe, return feature vector."""
    try:
        header, b64 = data_url.split(',', 1)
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

# Prediction state
_pred_buffer = []
_PRED_BUFFER_LEN = 12
_model = None
_encoder = None
_model_lock = threading.Lock()

def ensure_model():
    global _model, _encoder
    if _model is None:
        _model, _encoder = load_model()
    return _model is not None

def predict_sign(features):
    global _pred_buffer
    if not ensure_model(): return None, 0.0
    proba = _model.predict_proba([features])[0]
    idx = np.argmax(proba)
    conf = float(proba[idx])
    if conf < 0.55: return None, conf
    label = _encoder.classes_[idx]
    _pred_buffer.append(label)
    if len(_pred_buffer) > _PRED_BUFFER_LEN: _pred_buffer.pop(0)
    if len(_pred_buffer) < 8: return None, conf
    from collections import Counter
    top, cnt = Counter(_pred_buffer).most_common(1)[0]
    return (top, conf) if cnt >= 8 else (None, conf)

# Collect state
_collect_data = None
_collect_lock = threading.Lock()

def get_collect_data():
    global _collect_data
    if _collect_data is None: _collect_data = load_data()
    return _collect_data

# ─────────────────────────────────────────────
# HTTP HANDLER
# ─────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass  # suppress logs

    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', len(body))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/' or path == '/index.html':
            body = HTML_PAGE.encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)

        elif path == '/stats':
            self.send_json(get_stats())

        elif path == '/model_status':
            m, e = load_model()
            if m and e:
                saved = pickle.load(open(MODEL_PATH, 'rb'))
                self.send_json({"loaded": True, "accuracy": round(saved.get("accuracy",0)*100,1), "classes": len(e.classes_)})
            else:
                self.send_json({"loaded": False})
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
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
                collected = False
                total = 0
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
                result = train_model()
                global _model, _encoder
                _model, _encoder = None, None  # force reload
                self.send_json(result)
            except Exception as e:
                self.send_json({"success": False, "error": str(e)})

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


def run(port=5000):
    print(f"""
╔══════════════════════════════════════════════════╗
║   🤟  SignSpeak — Sign Language Interpreter      ║
╠══════════════════════════════════════════════════╣
║                                                  ║
║   Server running at:                             ║
║   ➜  http://localhost:{port}                     ║
║                                                  ║
║   STEPS TO GET STARTED:                          ║
║   1. Open the URL in your browser                ║
║   2. Go to 'Collect Data' tab                    ║
║   3. Record 60-80 samples per sign               ║
║   4. Go to 'Train Model' and click Train         ║
║   5. Go to 'Live Interpreter' and start signing! ║
║                                                  ║
║   Press Ctrl+C to stop the server               ║
╚══════════════════════════════════════════════════╝
    """)
    server = HTTPServer(('0.0.0.0', port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[STOPPED] Server shut down.")

if __name__ == '__main__':
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    run(port)
