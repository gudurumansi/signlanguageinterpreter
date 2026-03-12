#!/usr/bin/env python3
"""
========================================================
 SignSpeak — Dataset Downloader & Trainer
 Uses: Google ASL Signs (Kaggle) — MediaPipe landmarks
========================================================

DATASET: Google - Isolated Sign Language Recognition
SOURCE : https://www.kaggle.com/competitions/asl-signs
FORMAT : Parquet files with 543 MediaPipe landmark columns per frame
LICENSE: Non-commercial research / educational use

All 32 of our target signs are present in this 250-word dataset.
Each sign has ~200+ video samples from diverse signers.
"""

import os, sys, json, pickle, warnings, time, argparse
import numpy as np
from collections import Counter
warnings.filterwarnings('ignore')

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RAW_DIR     = os.path.join(DATA_DIR, "raw")          # raw Kaggle parquet files
PROC_PATH   = os.path.join(DATA_DIR, "training_data.json")  # processed features

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)

# ── Our 32 target signs (lowercase = how they appear in Kaggle dataset) ──────
TARGET_SIGNS_LOWER = [
    "hello", "thank you", "please", "sorry", "yes", "no",
    "help", "stop", "wait", "go",
    "water", "food", "hungry", "drink", "home", "school", "work",
    "what", "where", "who", "why", "how",
    "mother", "father", "friend", "teacher",
    "come", "leave", "open", "close", "give", "take"
]

# Display names (UPPERCASE for UI)
SIGN_DISPLAY = {s: s.upper() for s in TARGET_SIGNS_LOWER}

# ── MediaPipe landmark indices we use (matching our extractor) ────────────────
# Google ASL parquet columns: x_face_0..x_face_467, x_left_hand_0..20, x_right_hand_0..20, x_pose_0..32
# We extract: both hands (21×3×2=126) + upper body pose (12×3=36) = 162 features

POSE_UPPER_IDX = [11, 12, 13, 14, 15, 16, 23, 24, 0, 1, 2, 4]  # same as our extractor


def parquet_to_features(parquet_path):
    """
    Convert a Google ASL Signs parquet file to feature vectors.
    Each parquet file = one sign video = multiple frames.
    We aggregate across frames to get a single 162-dim vector per sample.
    
    Returns list of feature vectors (one per temporal window/frame-group).
    """
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    
    features_list = []
    frames = df['frame'].unique() if 'frame' in df.columns else [0]
    
    # Process every 2nd frame to get independent samples per video
    for frame_idx in frames[::2]:
        if 'frame' in df.columns:
            fdf = df[df['frame'] == frame_idx]
        else:
            fdf = df
        
        feat = []
        
        # ── Hands ──────────────────────────────────────────────────────────
        for hand in ['left_hand', 'right_hand']:
            hand_pts = []
            for i in range(21):
                x_col = f'x_{hand}_{i}'
                y_col = f'y_{hand}_{i}'
                z_col = f'z_{hand}_{i}'
                if x_col in fdf.columns:
                    x = fdf[x_col].values
                    y = fdf[y_col].values
                    z = fdf[z_col].values if z_col in fdf.columns else np.zeros_like(x)
                    x = float(x[0]) if len(x) > 0 else 0.0
                    y = float(y[0]) if len(y) > 0 else 0.0
                    z = float(z[0]) if len(z) > 0 else 0.0
                else:
                    x, y, z = 0.0, 0.0, 0.0
                hand_pts.append([x, y, z])
            
            pts = np.array(hand_pts)
            # Check if hand is present (not all zeros)
            if np.abs(pts).sum() > 0.01:
                pts -= pts[0]  # normalize relative to wrist
                sc = np.max(np.abs(pts)) + 1e-9
                pts /= sc
            feat.extend(pts.flatten().tolist())
        
        # ── Upper body pose ────────────────────────────────────────────────
        for idx in POSE_UPPER_IDX:
            x_col = f'x_pose_{idx}'
            y_col = f'y_pose_{idx}'
            z_col = f'z_pose_{idx}'
            if x_col in fdf.columns:
                x = float(fdf[x_col].values[0]) if len(fdf[x_col].values) > 0 else 0.0
                y = float(fdf[y_col].values[0]) if len(fdf[y_col].values) > 0 else 0.0
                z = float(fdf[z_col].values[0]) if len(fdf[z_col].values) > 0 else 0.0
            else:
                x, y, z = 0.0, 0.0, 0.0
            feat.extend([x, y, z])
        
        assert len(feat) == 162, f"Expected 162 features, got {len(feat)}"
        features_list.append(feat)
    
    return features_list


def process_google_asl_dataset(kaggle_data_dir):
    """
    Process the Google ASL Signs Kaggle dataset.
    
    Expected directory structure after downloading from Kaggle:
      kaggle_data_dir/
        train.csv                    ← maps path → sign label
        sign_to_prediction_index_map.json
        train_landmark_files/
          [participant_id]/
            [sequence_id].parquet    ← one file per signing video
    
    Args:
        kaggle_data_dir: path to the unzipped Kaggle competition folder
    """
    import pandas as pd
    
    train_csv = os.path.join(kaggle_data_dir, "train.csv")
    if not os.path.exists(train_csv):
        print(f"ERROR: train.csv not found at {train_csv}")
        print("Make sure you've downloaded and unzipped the Kaggle dataset.")
        return False
    
    print(f"[LOAD] Reading train.csv...")
    df = pd.read_csv(train_csv)
    print(f"[INFO] Total rows: {len(df)}, columns: {list(df.columns)}")
    
    # Filter to our target signs only
    df['sign_lower'] = df['sign'].str.lower()
    df_target = df[df['sign_lower'].isin(TARGET_SIGNS_LOWER)]
    print(f"[FILTER] {len(df_target)} samples for our {len(TARGET_SIGNS_LOWER)} target signs")
    
    counts = Counter(df_target['sign_lower'])
    print("\n[SAMPLES PER SIGN]")
    for sign in TARGET_SIGNS_LOWER:
        cnt = counts.get(sign, 0)
        bar = "█" * min(cnt // 5, 40)
        print(f"  {sign:<15} {bar} ({cnt})")
    
    # Process each file
    all_features = []
    all_labels = []
    errors = 0
    
    total = len(df_target)
    print(f"\n[PROCESSING] {total} video files...")
    
    for i, (_, row) in enumerate(df_target.iterrows()):
        if i % 100 == 0:
            pct = i / total * 100
            print(f"  Progress: {i}/{total} ({pct:.0f}%) | Errors: {errors}", end='\r')
        
        # path column in Google ASL is like "train_landmark_files/12345/67890.parquet"
        parquet_rel = row.get('path', '')
        parquet_path = os.path.join(kaggle_data_dir, parquet_rel)
        
        if not os.path.exists(parquet_path):
            errors += 1
            continue
        
        try:
            feats = parquet_to_features(parquet_path)
            sign_label = SIGN_DISPLAY[row['sign_lower']]  # uppercase
            for f in feats:
                all_features.append(f)
                all_labels.append(sign_label)
        except Exception as e:
            errors += 1
            continue
    
    print(f"\n[DONE] Processed {len(all_features)} feature vectors, {errors} errors")
    
    # Save processed data
    data = {"samples": all_features, "labels": all_labels}
    with open(PROC_PATH, 'w') as f:
        json.dump(data, f)
    print(f"[SAVED] → {PROC_PATH}")
    
    return True


def train_model():
    """Train Random Forest on processed landmark features."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score, classification_report
    
    if not os.path.exists(PROC_PATH):
        print("ERROR: No processed data found. Run 'process' first.")
        return
    
    print("[TRAIN] Loading processed features...")
    with open(PROC_PATH) as f:
        data = json.load(f)
    
    X = np.array(data["samples"])
    y = np.array(data["labels"])
    print(f"[TRAIN] X: {X.shape}, classes: {len(set(y))}")
    
    # Show class distribution
    counts = Counter(y)
    print("[TRAIN] Samples per class:")
    for sign in sorted(counts.keys()):
        print(f"  {sign:<15} {counts[sign]}")
    
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=0.15, random_state=42, stratify=y_enc
    )
    print(f"[TRAIN] Train: {len(X_tr)}, Test: {len(X_te)}")
    
    print("[TRAIN] Fitting Random Forest (200 trees)...")
    t0 = time.time()
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    
    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    
    print(f"\n[RESULT] Accuracy: {acc*100:.1f}%  (trained in {elapsed:.0f}s)")
    print("\n[CLASSIFICATION REPORT]")
    print(classification_report(y_te, y_pred, target_names=le.classes_))
    
    model_path = os.path.join(MODELS_DIR, "sign_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump({
            "model": clf,
            "encoder": le,
            "accuracy": float(acc),
            "classes": le.classes_.tolist(),
            "feature_dim": X.shape[1],
            "trained_on": "Google ASL Signs (Kaggle)",
            "n_train": len(X_tr),
            "n_test": len(X_te)
        }, f)
    print(f"[SAVED] Model → {model_path}")
    return acc


def show_download_instructions():
    """Print step-by-step dataset download instructions."""
    print("""
╔══════════════════════════════════════════════════════════════════════════╗
║          HOW TO DOWNLOAD THE GOOGLE ASL SIGNS DATASET                   ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  DATASET: Google - Isolated Sign Language Recognition (Kaggle)           ║
║  URL    : https://www.kaggle.com/competitions/asl-signs                 ║
║  SIZE   : ~3.4 GB (contains 250 words, we use 32 of them)               ║
║  FORMAT : MediaPipe landmark parquet files (no raw video needed!)        ║
║                                                                          ║
║  ── OPTION A: Kaggle CLI (fastest) ─────────────────────────────────    ║
║                                                                          ║
║  1. Install Kaggle CLI:                                                  ║
║     pip install kaggle                                                   ║
║                                                                          ║
║  2. Get your API key:                                                    ║
║     • Go to kaggle.com → Profile → Settings → API → Create New Token    ║
║     • Save kaggle.json to ~/.kaggle/kaggle.json                          ║
║     • chmod 600 ~/.kaggle/kaggle.json                                    ║
║                                                                          ║
║  3. Accept competition rules (one time):                                 ║
║     • Visit: https://www.kaggle.com/competitions/asl-signs/rules        ║
║     • Click "I Understand and Accept"                                    ║
║                                                                          ║
║  4. Download:                                                            ║
║     mkdir -p data/raw/google_asl                                        ║
║     kaggle competitions download -c asl-signs -p data/raw/google_asl   ║
║     cd data/raw/google_asl && unzip asl-signs.zip && cd -               ║
║                                                                          ║
║  ── OPTION B: Browser Download ─────────────────────────────────────    ║
║                                                                          ║
║  1. Go to: https://www.kaggle.com/competitions/asl-signs/data          ║
║  2. Accept rules if prompted                                             ║
║  3. Click "Download All" (~3.4 GB zip)                                   ║
║  4. Unzip to: data/raw/google_asl/                                      ║
║                                                                          ║
║  ── AFTER DOWNLOADING, RUN: ────────────────────────────────────────    ║
║                                                                          ║
║     python dataset_trainer.py process --dir data/raw/google_asl        ║
║     python dataset_trainer.py train                                     ║
║     python dataset_trainer.py evaluate                                  ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
""")


def evaluate_model():
    """Show model stats and per-class accuracy."""
    model_path = os.path.join(MODELS_DIR, "sign_model.pkl")
    if not os.path.exists(model_path):
        print("No model found. Train first!"); return
    
    with open(model_path, 'rb') as f:
        saved = pickle.load(f)
    
    print(f"""
╔══════════════════════════════════════════════╗
║           MODEL EVALUATION REPORT           ║
╠══════════════════════════════════════════════╣
║  Accuracy    : {saved['accuracy']*100:>5.1f}%                       ║
║  Trained on  : {saved.get('trained_on','?'):<30} ║
║  Classes     : {len(saved['classes']):<5}                          ║
║  Train size  : {saved.get('n_train','?'):<5}                          ║
║  Test size   : {saved.get('n_test','?'):<5}                          ║
║  Feature dim : {saved.get('feature_dim', 162):<5}                          ║
╚══════════════════════════════════════════════╝

Classes recognized: {', '.join(saved['classes'])}
""")


def demo_on_webcam():
    """Quick webcam demo using the trained model."""
    model_path = os.path.join(MODELS_DIR, "sign_model.pkl")
    if not os.path.exists(model_path):
        print("No model found. Train first!"); return
    
    print("Starting webcam demo... (requires MediaPipe model files)")
    print("See web_server.py for the full web UI demo")
    
    try:
        sys.path.insert(0, BASE_DIR)
        from sign_recognizer import RealtimeRecognizer
        rec = RealtimeRecognizer()
        rec.run()
    except ImportError:
        print("Import error — run from the sign_language/ directory")
    except Exception as e:
        print(f"Error: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# ALTERNATIVE: If you can't download Kaggle, use this synthetic data generator
# to verify the pipeline works end-to-end before using real data
# ─────────────────────────────────────────────────────────────────────────────
def generate_synthetic_data(n_per_class=150):
    """
    Generate synthetic landmark data to test the pipeline.
    Each sign gets a unique random "fingerprint" with noise.
    This lets you verify the full train→inference pipeline works.
    NOTE: Synthetic data won't recognize real signs! Use for testing only.
    """
    print(f"[SYNTHETIC] Generating {n_per_class} samples per sign ({len(TARGET_SIGNS_LOWER)} signs)...")
    
    np.random.seed(42)
    all_features = []
    all_labels = []
    
    # Give each sign a unique base pattern
    sign_bases = {sign: np.random.randn(162) * 0.3 for sign in TARGET_SIGNS_LOWER}
    
    for sign in TARGET_SIGNS_LOWER:
        base = sign_bases[sign]
        label = SIGN_DISPLAY[sign]
        for _ in range(n_per_class):
            # Add noise around the base pattern
            feat = base + np.random.randn(162) * 0.1
            all_features.append(feat.tolist())
            all_labels.append(label)
    
    data = {"samples": all_features, "labels": all_labels}
    with open(PROC_PATH, 'w') as f:
        json.dump(data, f)
    
    total = len(all_features)
    print(f"[SYNTHETIC] Generated {total} samples → {PROC_PATH}")
    print("[SYNTHETIC] NOTE: These are fake! Train on real data for actual recognition.")
    return total


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SignSpeak Dataset Trainer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  download-info    Show how to download the Google ASL Signs dataset
  process          Process raw Kaggle parquet files into features
  train            Train the Random Forest classifier
  evaluate         Show model accuracy and class list
  demo             Run webcam demo with trained model
  synthetic        Generate fake data (for pipeline testing only)
  
Example workflow:
  python dataset_trainer.py download-info
  # ... download data from Kaggle ...
  python dataset_trainer.py process --dir data/raw/google_asl
  python dataset_trainer.py train
  python dataset_trainer.py evaluate
  python web_server.py   # launch web UI
        """
    )
    parser.add_argument('command', choices=[
        'download-info', 'process', 'train', 'evaluate', 'demo', 'synthetic'
    ])
    parser.add_argument('--dir', default='data/raw/google_asl',
                        help='Path to downloaded Kaggle dataset folder')
    parser.add_argument('--samples', type=int, default=150,
                        help='Samples per class for synthetic data')
    args = parser.parse_args()

    if args.command == 'download-info':
        show_download_instructions()
    
    elif args.command == 'process':
        kaggle_dir = os.path.abspath(args.dir)
        print(f"[PROCESS] Looking for dataset at: {kaggle_dir}")
        if not os.path.exists(kaggle_dir):
            print(f"ERROR: Directory not found: {kaggle_dir}")
            print("Run 'python dataset_trainer.py download-info' for download instructions.")
            sys.exit(1)
        ok = process_google_asl_dataset(kaggle_dir)
        if ok:
            print("\nNext step: python dataset_trainer.py train")
    
    elif args.command == 'train':
        train_model()
        print("\nNext step: python web_server.py")
    
    elif args.command == 'evaluate':
        evaluate_model()
    
    elif args.command == 'demo':
        demo_on_webcam()
    
    elif args.command == 'synthetic':
        generate_synthetic_data(args.samples)
        print("\nNext step: python dataset_trainer.py train")
